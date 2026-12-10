function verify_two_rooms_subgoal_contracts(request_file, output_file)
% verify_two_rooms_subgoal_contracts - prove one reach-avoid contract per
%    sub-goal of the two-room NSBT with CORA and write them to JSON.
%
% Syntax:
%    verify_two_rooms_subgoal_contracts(request_file, output_file)
%
% Inputs:
%    request_file - JSON written by verify_two_rooms_contracts.py
%    output_file  - JSON destination for the contracts
%
% Sub-goal i (network i), started anywhere in its start box S_i, ticked every
% control period while the tree's region rule selects it:
%
%    stays in the free space for all time (CORA's time-interval sets),
%    while not exited:  position at relative tick k in the box P_{i,k},
%                       and the region rule selects i,
%    exits (crosses its exit line) at a relative tick in [a_i, b_i],
%                       at most one period's travel past the line,
%    on exiting:        state in the exit box E_i = S_{i+1}, rule selects i + 1.
%
% The last sub-goal never exits, and is in the goal set at every relative tick
% in [g_lo, g_hi]: request.goal_ticks if given, else the ticks at which the
% horizon can fall given [a_j, b_j].
%
% The hand-off E_i is kept as one box per exit tick (exit_pieces; exit_set is
% their hull), and sub-goal i + 1 verifies each piece on its own: the hull
% over ticks mixes states from different points of a turn, and grows the
% next sub-goal's sets for nothing.
%
% At each tick the reachable set is split by the exit line (an enclosure of
% each part by a zonotope), the exited part is boxed into E_i, and only the
% remaining part is propagated. If a check fails, S_i is bisected and each
% half is verified separately (the contract is still stated over S_i).
%
% The output is rewritten after every sub-goal. If request.resume_file names
% an earlier output, its VERIFIED contracts whose fingerprint (computed by
% verify_two_rooms_contracts.py) matches, proven with the same CORA version,
% are reused instead of re-proven.
%
% Control disturbance: if request.control_disturbance = [e1, e2] is nonzero,
% the plant is dv = u1 + w1, dtheta = u2 + w2 with any |w_j| <= e_j, varying
% arbitrarily in time (a CORA uncertain input), and every contract holds for
% all such w. It covers actuation error, and latency or actuator lag as long
% as the applied control stays within e of the network's current output.

% ------------------------------ BEGIN CODE -------------------------------

request = jsondecode(fileread(request_file));
options = aux_reachOptions(request.cora_options);
walls = aux_wallCells(request.free_space, request.grid_cell);
disturbance = aux_disturbance(request);

timerVal = tic;
previous = aux_previousContracts(request);
startPieces = {interval(request.initial_set.lower, request.initial_set.upper)};
% the first contract assumes the tree runs sub-goal 1 everywhere in the initial set
if ~isequal(aux_possibleRegions(startPieces{1}, request.regions, []), 1)
    error('The initial set is not entirely in the first sub-goal''s region.');
end
entryWindow = [0, 0];   % global ticks at which the current sub-goal can be entered
phases = request.phases;
contracts = {};
for i = 1:numel(phases)
    phase = aux_phase(phases, i, request, entryWindow);
    contract = aux_reusable(previous, phase);
    if isempty(contract)
        nn = neuralNetwork.readONNXNetwork(phase.network);
        if any(disturbance)
            sys = neurNetContrSys(nonlinearSys(@aux_dynamicsDisturbed), nn, request.control_period);
        else
            sys = neurNetContrSys(nonlinearSys(@aux_dynamics), nn, request.control_period);
        end
        contract = aux_verifyPhase(sys, startPieces, phase, request, options, walls, disturbance);
        contract.start_set = aux_boxStruct(aux_hull(startPieces));
        contract.start_pieces = cellfun(@aux_boxStruct, startPieces, 'UniformOutput', false);
        contract.fingerprint = phase.fingerprint;
        contract.cora_version = CORAVERSION;
        contract.control_disturbance = disturbance;
        fprintf('%s: %s, %d start piece(s), %d branch(es), %.1f s\n', phase.name, contract.status, ...
            numel(startPieces), contract.branches, contract.wall_sec);
    else
        fprintf('%s: %s, reused from %s\n', phase.name, contract.status, request.resume_file);
    end
    contracts{end+1} = contract; %#ok<AGROW>
    % write after every sub-goal, so a later failure keeps the proven contracts
    aux_write(output_file, contracts, numel(phases), toc(timerVal));
    if ~strcmp(contract.status, 'VERIFIED') || phase.is_last
        break
    end
    startPieces = aux_boxes(contract.exit_pieces);
    entryWindow = entryWindow + contract.exit_ticks(:)';
end
result = aux_write(output_file, contracts, numel(phases), toc(timerVal));
fprintf('overall: %s in %.1f s\n', result.status, result.wall_sec);

end


function result = aux_write(output_file, contracts, numPhases, wallSec)
result.cora_version = CORAVERSION;
result.wall_sec = wallSec;
result.contracts = contracts;
result.status = 'VERIFIED';
if numel(contracts) < numPhases || ~strcmp(contracts{end}.status, 'VERIFIED')
    result.status = 'UNKNOWN';
end
fid = fopen(output_file, 'w');
fprintf(fid, '%s\n', jsonencode(result, 'PrettyPrint', true));
fclose(fid);
end

function previous = aux_previousContracts(request)
% contracts of an earlier run (request.resume_file), or {} if there is none
previous = {};
if ~isfield(request, 'resume_file') || isempty(request.resume_file) || ~isfile(request.resume_file), return, end
old = jsondecode(fileread(request.resume_file));
if ~isfield(old, 'contracts'), return, end
previous = old.contracts;
if isstruct(previous), previous = num2cell(previous); end
end

function contract = aux_reusable(previous, phase)
% a VERIFIED contract of an earlier run with the same fingerprint (the same
% sub-goal, networks so far, geometry and CORA settings), or []
contract = [];
for j = 1:numel(previous)
    c = previous{j};
    % the fingerprint covers the request and this file, not CORA itself: require the same version
    if isfield(c, 'fingerprint') && strcmp(c.fingerprint, phase.fingerprint) && strcmp(c.status, 'VERIFIED') ...
            && isfield(c, 'cora_version') && strcmp(c.cora_version, CORAVERSION)
        contract = c; return
    end
end
end


% Auxiliary functions -----------------------------------------------------

function dx = aux_dynamics(x, u)
% NAV's dynamics.m: state [x; y; v; theta]
dx = [x(3)*cos(x(4)); x(3)*sin(x(4)); u(1); u(2)];
end

function dx = aux_dynamicsDisturbed(x, u)
% NAV's dynamics with the network's control u(1:2) disturbed by u(3:4), CORA's uncertain input
dx = [x(3)*cos(x(4)); x(3)*sin(x(4)); u(1) + u(3); u(2) + u(4)];
end

function e = aux_disturbance(request)
% bound on |w| per control, [0 0] (no disturbance) if not requested
e = [0 0];
if isfield(request, 'control_disturbance') && ~isempty(request.control_disturbance)
    e = reshape(request.control_disturbance, 1, []);
end
if numel(e) ~= 2 || any(e < 0)
    error('control_disturbance must be two non-negative bounds.');
end
end

function options = aux_reachOptions(cora)
options.alg = cora.alg;
options.tensorOrder = cora.tensor_order;
options.taylorTerms = cora.taylor_terms;
options.zonotopeOrder = cora.zonotope_order;
options.timeStep = cora.time_step;
options.nn.poly_method = cora.poly_method;
% CORA's nnHelper.reducePolyZono (reached only through num_generators) halves the
% even-exponent generators twice and shifts the centre by g/4 instead of g/2: an
% unsound enclosure. Never set it.
if isfield(cora, 'num_generators') && ~isempty(cora.num_generators)
    error('cora.num_generators is forbidden: CORA''s reducePolyZono is unsound (see the comment above).');
end
if strcmp(cora.alg, 'poly')
    options.errorOrder = cora.error_order;
    options.intermediateOrder = cora.intermediate_order;
    options.polyZono.maxDepGenOrder = cora.poly_zono.max_dep_gen_order;
    options.polyZono.maxPolyZonoRatio = cora.poly_zono.max_poly_zono_ratio;
    options.polyZono.restructureTechnique = cora.poly_zono.restructure_technique;
end
end

function S = aux_initialSet(I, options)
% CORA's 'poly' algorithm propagates polynomial zonotopes
S = zonotope(I);
if strcmp(options.alg, 'poly'), S = polyZonotope(S); end
end

function phase = aux_phase(phases, i, request, entryWindow)
% one sub-goal's settings, with the goal-tick window for the last one
phase = phases(i);
if iscell(phases), phase = phases{i}; end
phase.index = i;
phase.is_last = (i == numel(phases));
if phase.is_last
    if isfield(request, 'goal_ticks') && ~isempty(request.goal_ticks)
        % a fixed window, the same for every chain (see verify_two_rooms_contracts.py)
        phase.goal_ticks = request.goal_ticks(:)';
    else
        % the horizon falls at relative tick horizon - entry, entry in entryWindow
        phase.goal_ticks = request.horizon_steps - fliplr(entryWindow);
    end
end
end

% --- one sub-goal --------------------------------------------------------

function contract = aux_verifyPhase(sys, startPieces, phase, request, options, walls, disturbance)
% the start set is the union of startPieces; each piece is verified (and split) on its own
timerVal = tic;
queue = reshape(cellfun(@(b) struct('box', b, 'depth', 0), startPieces, 'UniformOutput', false), 1, []);
contract = struct('name', phase.name, 'status', 'VERIFIED', 'branches', 0, 'failure', '');
acc = aux_emptyBranch();
while ~isempty(queue)
    item = queue{1}; queue(1) = [];
    [ok, branch, reason] = aux_runBranch(sys, item.box, phase, request, options, walls, disturbance);
    if ok
        fprintf('  %s: branch at depth %d verified\n', phase.name, item.depth);
        contract.branches = contract.branches + 1;
        acc = aux_accumulate(acc, branch);
        continue
    end
    fprintf('  %s: branch at depth %d failed (%s)\n', phase.name, item.depth, reason);
    if item.depth < request.max_split_depth
        queue = [queue, aux_split(sys, item)]; %#ok<AGROW>
    else
        contract.status = 'UNKNOWN';
        contract.failure = reason;
        break
    end
end
if strcmp(contract.status, 'VERIFIED')
    % the branches' boxes were checked separately; check their unions too
    reason = aux_checkUnions(acc, phase, request);
    if ~isempty(reason)
        contract.status = 'UNKNOWN'; contract.failure = reason;
    end
end
contract.wall_sec = toc(timerVal);
contract.stay_positions = aux_stayList(acc.stay);
if phase.is_last
    contract.goal_ticks = phase.goal_ticks;
elseif ~isnumeric(acc.exitBox)
    contract.exit_ticks = acc.exitTicks;
    contract.exit_set = aux_boxStruct(acc.exitBox);
    % the hand-off, one box per exit tick: the next sub-goal's start pieces
    contract.exit_pieces = aux_stayList(acc.exitPieces);
end
end

function reason = aux_checkUnions(acc, phase, request)
reason = '';
for k = 1:numel(acc.stay)
    if ~isnumeric(acc.stay{k}) && ~isequal(aux_possibleRegions(acc.stay{k}, request.regions, []), phase.index)
        reason = sprintf('union of the branches leaves the region at tick %d', k); return
    end
end
if phase.is_last, return, end
for k = 1:numel(acc.exitPieces)
    if ~isnumeric(acc.exitPieces{k}) && ~isequal(aux_possibleRegions(acc.exitPieces{k}, request.regions, phase), phase.index + 1)
        reason = sprintf('union of the hand-offs at tick %d leaves the next region', k); return
    end
end
end

function branch = aux_emptyBranch()
branch = struct('exitTicks', [inf, -inf], 'exitBox', [], 'exitPieces', {{}}, 'stay', {{}});
end

function list = aux_stayList(stay)
list = {};
for k = 1:numel(stay)
    if ~isnumeric(stay{k})
        list{end+1} = struct('tick', k, 'lower', infimum(stay{k}), 'upper', supremum(stay{k})); %#ok<AGROW>
    end
end
end

function [ok, branch, reason] = aux_runBranch(sys, box, phase, request, options, walls, disturbance)
% propagate one start box through the sub-goal, tick by tick
branch = aux_emptyBranch();
Z = aux_initialSet(box, options);
lastTick = request.max_phase_ticks;
if phase.is_last, lastTick = phase.goal_ticks(2); end
for k = 1:lastTick
    params = struct('tStart', 0, 'tFinal', request.control_period, 'R0', Z);
    if any(disturbance)
        params.U = zonotope(zeros(2, 1), diag(disturbance));
    end
    [R, res] = reach(sys, params, options);
    % On a set explosion CORA returns the sets computed so far with res = false instead of
    % raising: they cover only part of the period, so the wall check below would be incomplete.
    if ~res || numel(R) ~= 1 || abs(R(end).timePoint.time{end} - request.control_period) > 1e-12
        ok = false; reason = sprintf('CORA stopped early at tick %d', k); return
    end
    if aux_hitsWall(R(end).timeInterval.set, walls)
        ok = false; reason = sprintf('wall at tick %d', k); return
    end
    Zend = R(end).timePoint.set{end};
    if phase.is_last
        [ok, reason] = aux_checkLastTick(Zend, k, phase, request);
        if ~ok, return, end
        branch.stay = aux_addAt(branch.stay, k, aux_position(interval(Zend)));
        Z = Zend;
        continue
    end
    Iend = interval(Zend);
    if supremum(Iend(phase.exit_dim)) < phase.exit_bound
        % entirely exited
        [Zexit, hasExit, hasStay] = deal(Zend, true, false);
    elseif infimum(Iend(phase.exit_dim)) >= phase.exit_bound
        % entirely in the region: keep the (polynomial) set as it is
        [Zstay, hasExit, hasStay] = deal(Zend, false, true);
    else
        % straddling the exit line: split an enclosing zonotope by the line
        Zlin = zonotope(Zend);
        [Zexit, hasExit] = aux_intersectHalfspace(Zlin, phase.exit_dim, phase.exit_bound, true);
        [Zstay, hasStay] = aux_intersectHalfspace(Zlin, phase.exit_dim, phase.exit_bound, false);
        if hasStay && strcmp(options.alg, 'poly'), Zstay = polyZonotope(Zstay); end
    end
    if hasExit
        % a point exiting at tick k was on the region's side at tick k - 1,
        % so it is at most one period's travel past the exit line: cut the
        % enclosure to that band before boxing it (cutting only the box would
        % keep the other coordinates' range from the whole set past the line)
        travel = aux_maxSpeed(R(end).timeInterval.set) * request.control_period;
        [Zexit, hasExit] = aux_intersectHalfspace(zonotope(Zexit), phase.exit_dim, phase.exit_bound - travel, false);
    end
    if hasExit
        Ie = aux_clip(interval(Zexit), phase.exit_dim, phase.exit_bound - travel, phase.exit_bound);
        regions = aux_possibleRegions(Ie, request.regions, phase);
        if ~isequal(regions, phase.index + 1)
            ok = false; reason = sprintf('hand-off outside the next region at tick %d: %s, regions %s', ...
                k, aux_describe(Ie), mat2str(regions)); return
        end
        branch.exitBox = aux_union(branch.exitBox, Ie);
        branch.exitPieces = aux_addAt(branch.exitPieces, k, Ie);
        branch.exitTicks = [min(branch.exitTicks(1), k), max(branch.exitTicks(2), k)];
    end
    if ~hasStay
        ok = true; reason = ''; return
    end
    Is = aux_clip(interval(Zstay), phase.exit_dim, phase.exit_bound, inf);
    regions = aux_possibleRegions(Is, request.regions, []);
    if ~isequal(regions, phase.index)
        ok = false; reason = sprintf('left the region other than by the exit line at tick %d: %s, regions %s', ...
            k, aux_describe(Is), mat2str(regions)); return
    end
    branch.stay = aux_addAt(branch.stay, k, aux_position(Is));
    Z = Zstay;
end
ok = phase.is_last; reason = 'did not exit within max_phase_ticks';
end

function [ok, reason] = aux_checkLastTick(Zend, k, phase, request)
ok = true; reason = '';
I = interval(Zend);
if ~isequal(aux_possibleRegions(I, request.regions, []), phase.index)
    ok = false; reason = sprintf('left the last region at tick %d', k); return
end
if k >= phase.goal_ticks(1)
    goal = interval(request.goal_set.lower, request.goal_set.upper);
    if ~contains(goal, aux_position(I))
        ok = false; reason = sprintf('not in the goal set at tick %d', k);
    end
end
end

function acc = aux_accumulate(acc, branch)
acc.exitTicks = [min(acc.exitTicks(1), branch.exitTicks(1)), max(acc.exitTicks(2), branch.exitTicks(2))];
acc.exitBox = aux_union(acc.exitBox, branch.exitBox);
for k = 1:numel(branch.exitPieces)
    if ~isnumeric(branch.exitPieces{k}), acc.exitPieces = aux_addAt(acc.exitPieces, k, branch.exitPieces{k}); end
end
for k = 1:numel(branch.stay)
    if ~isnumeric(branch.stay{k}), acc.stay = aux_addAt(acc.stay, k, branch.stay{k}); end
end
end

function stay = aux_addAt(stay, k, I)
% union I into the k-th box of a list of boxes ([] = no box yet)
if numel(stay) < k, stay{k} = []; end
stay{k} = aux_union(stay{k}, I);
end

function children = aux_split(sys, item)
% bisect the box along the dimension CORA's verify would split
box = item.box;
weight = rad(box) .* mean(abs(sys.nn.calcSensitivity(center(box))), 1)';
[~, n] = max(weight);
[lower, upper] = deal(infimum(box), supremum(box));
middle = (lower(n) + upper(n)) / 2;
upperLeft = upper; upperLeft(n) = middle;
lowerRight = lower; lowerRight(n) = middle;
children = {struct('box', interval(lower, upperLeft), 'depth', item.depth + 1), ...
            struct('box', interval(lowerRight, upper), 'depth', item.depth + 1)};
end

% --- sets ----------------------------------------------------------------

function [Zout, nonempty] = aux_intersectHalfspace(Z, dim, bound, below)
% zonotope enclosing Z ∩ {x(dim) <= bound} (below) or Z ∩ {x(dim) >= bound}:
% with Z = c + G beta, the constraint is w' beta >= d, and each beta_i is
% tightened to the interval it can take while the constraint stays satisfiable
c = center(Z); G = generators(Z);
sgn = 1; if below, sgn = -1; end
w = sgn * G(dim, :)';
d = sgn * (bound - c(dim));
slack = sum(abs(w));
nonempty = slack >= d;
if ~nonempty, Zout = []; return, end
lower = -ones(size(w)); upper = ones(size(w));
need = d - (slack - abs(w));   % w_i beta_i >= need_i
pos = w > 0; neg = w < 0;
lower(pos) = max(-1, need(pos) ./ w(pos));
upper(neg) = min(1, need(neg) ./ w(neg));
Zout = zonotope(c + G * ((lower + upper) / 2), G * diag((upper - lower) / 2));
end

function regions = aux_possibleRegions(I, rules, phase)
% indices of the region rules (first match wins) that can select a position
% in the box I. With `phase`, I is a hand-off box: its points are strictly
% below the exit line, so if its upper face lies on the line (the box was
% clipped there) that face is open and not a candidate; the midpoint below it
% stands for the open interval, on which the rule is constant.
lo = infimum(I); hi = supremum(I);
xs = aux_candidates(lo(1), hi(1), rules, 'x_min');
ys = aux_candidates(lo(2), hi(2), rules, 'y_min');
if ~isempty(phase)
    d = phase.exit_dim;
    if hi(d) == phase.exit_bound && lo(d) < hi(d)
        if d == 1, xs(xs == hi(1)) = []; else, ys(ys == hi(2)) = []; end
    end
end
regions = [];
for x = xs
    for y = ys
        regions(end+1) = aux_ruleAt(x, y, rules); %#ok<AGROW>
    end
end
regions = unique(regions);
end

function vals = aux_candidates(lo, hi, rules, field)
% a point on every face of the threshold arrangement within [lo, hi]
t = [];
for r = 1:numel(rules)
    rule = rules(r); if iscell(rules), rule = rules{r}; end
    if isfield(rule, field) && rule.(field) > lo && rule.(field) < hi
        t(end+1) = rule.(field); %#ok<AGROW>
    end
end
pts = unique([lo, hi, t]);
vals = unique([pts, (pts(1:end-1) + pts(2:end)) / 2]);
end

function idx = aux_ruleAt(x, y, rules)
idx = numel(rules);
for r = 1:numel(rules)
    rule = rules(r); if iscell(rules), rule = rules{r}; end
    if (~isfield(rule, 'x_min') || x >= rule.x_min) && (~isfield(rule, 'y_min') || y >= rule.y_min)
        idx = r; return
    end
end
end

function walls = aux_wallCells(freeSpace, cell)
% the grid cells around and between the free boxes that no free box covers,
% inflated by WALL_MARGIN so that rounding in the grid edges never opens a gap
WALL_MARGIN = 1e-9;
first = round(min(freeSpace(:, [1 3]), [], 1) / cell) - 1;
last = round(max(freeSpace(:, [2 4]), [], 1) / cell);
walls = {};
for ix = first(1):last(1)
    for iy = first(2):last(2)
        c = ([ix, iy] + 0.5) * cell;
        free = any(c(1) >= freeSpace(:, 1) & c(1) <= freeSpace(:, 2) & c(2) >= freeSpace(:, 3) & c(2) <= freeSpace(:, 4));
        if ~free
            walls{end+1} = interval([ix; iy] * cell - WALL_MARGIN, ([ix; iy] + 1) * cell + WALL_MARGIN); %#ok<AGROW>
        end
    end
end
end

function hit = aux_hitsWall(sets, walls)
% exact zonotope-box test on a zonotope enclosure of each (possibly polynomial) set
hit = false;
for j = 1:numel(sets)
    Zxy = zonotope(project(sets{j}, [1 2]));
    Ixy = interval(Zxy);
    for w = 1:numel(walls)
        if isIntersecting(Ixy, walls{w}) && isIntersecting(Zxy, walls{w}, 'exact')
            hit = true; return
        end
    end
end
end

function speed = aux_maxSpeed(sets)
% largest |v| over the period's time-interval sets (state [x y v theta])
speed = 0;
for j = 1:numel(sets)
    V = interval(project(sets{j}, 3));
    speed = max([speed, abs(infimum(V)), abs(supremum(V))]);
end
end

function I = aux_clip(I, dim, lo, hi)
% the true part lies in both the enclosure's box and the halfspace
lower = infimum(I); upper = supremum(I);
lower(dim) = max(lower(dim), lo); upper(dim) = min(upper(dim), hi);
I = interval(lower, upper);
end

function text = aux_describe(I)
lo = infimum(I); hi = supremum(I);
text = sprintf('x [%.3f, %.3f] y [%.3f, %.3f]', lo(1), hi(1), lo(2), hi(2));
end

function P = aux_position(I)
P = project(I, [1 2]);
end

function U = aux_union(U, I)
% interval hull; [] stands for the empty set
if isnumeric(U), U = I; elseif ~isnumeric(I), U = interval(min(infimum(U), infimum(I)), max(supremum(U), supremum(I))); end
end

function H = aux_hull(boxes)
H = [];
for j = 1:numel(boxes), H = aux_union(H, boxes{j}); end
end

function boxes = aux_boxes(list)
% boxes from a JSON list of {lower, upper} (a struct array once decoded)
if isstruct(list), list = num2cell(list); end
boxes = cellfun(@(b) interval(b.lower(:), b.upper(:)), list, 'UniformOutput', false);
end

function s = aux_boxStruct(I)
s = struct('lower', infimum(I), 'upper', supremum(I));
end

% ------------------------------ END OF CODE ------------------------------
