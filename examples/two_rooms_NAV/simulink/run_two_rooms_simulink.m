function [summary, out] = run_two_rooms_simulink(varargin)
%RUN_TWO_ROOMS_SIMULINK Run the two-room Simulink model from the 204 initial states.
%
%   summary = run_two_rooms_simulink()                         % ideal: what CORA verified
%   summary = run_two_rooms_simulink('delay', 0.05)            % 50 ms actuation latency
%   summary = run_two_rooms_simulink('jitter', 0.04)           % + uniform [0, 40] ms per tick
%   summary = run_two_rooms_simulink('noise', [0.02 0.02 0 0.02])  % uniform sensor noise bounds
%   summary = run_two_rooms_simulink('tau', 0.1)               % 100 ms first-order actuator lag
%   summary = run_two_rooms_simulink('noise', [0.1 0.1 0 0], 'hyst', 0.3)  % region-rule hysteresis
%   summary = run_two_rooms_simulink(..., 'output', 'results/ideal.json', 'runs', 1:20)
%   [summary, out] = run_two_rooms_simulink(...)          % also the Simulink.SimulationOutput array
%
% Per run it records the smallest clearance between the robot's centre and a wall cell over the
% whole continuous trajectory (every solver step, max_step apart), whether the centre ever enters a
% wall, the sub-goal order (Stateflow monitor), and the goal at the horizon. Because the clearance
% is the distance to the nearest wall, a robot of radius r collides iff clearance < r, so one sweep
% gives the radius margin directly.
%
% With no faults it also compares the states at the ticks with simulate_two_rooms.py's.

opt = parse_options(varargin{:});
here = fileparts(mfilename('fullpath'));
data = load(fullfile(here, 'two_rooms_simulink_data.mat'));
monitor = jsondecode(fileread(fullfile(here, opt.monitor)));   % export_contract_monitor.py
mdl = 'two_rooms_nav_sim';
if ~isfile(fullfile(here, [mdl '.slx'])), build_two_rooms_model(mdl); end
load_system(fullfile(here, [mdl '.slx']));

T = data.control_period;
K = double(data.horizon_steps);
runs = opt.runs;
if isempty(runs), runs = 1:size(data.initial_states, 1); end
% latency = lag_ticks whole periods + a fraction below one period (plus jitter)
lag_ticks = floor(opt.delay / T + 1e-9);
delay_frac = max(opt.delay - lag_ticks * T, 0);
if delay_frac + opt.jitter >= T || lag_ticks > 10
    error('need (delay mod T) + jitter < T (%.3f s) and delay <= 10 T', T);
end

base = base_params(data);
in = Simulink.SimulationInput.empty;
for r = runs
    P = base;
    rng(opt.seed + r);
    P.noise = (2 * rand(K + 1, 4) - 1) .* reshape(opt.noise, 1, 4);
    P.delay = delay_frac + opt.jitter * rand(K + 1, 1);
    P.lag_ticks = lag_ticks;
    P.tau = opt.tau;
    P.hyst = opt.hyst;
    % drawn last, so the other faults' draws (and earlier results) do not change
    P.udist = (2 * (rand(K + 1, 2) > 0.5) - 1) .* reshape(opt.udist, 1, 2);
    si = Simulink.SimulationInput(mdl);
    si = si.setVariable('P', P);
    si = si.setVariable('x0', [data.initial_states(r, :).'; 0; 0]);
    si = si.setVariable('T', T);
    si = si.setVariable('stop_time', K * T);
    si = si.setVariable('max_step', opt.max_step);
    in(end + 1) = si; %#ok<AGROW>
end

t0 = tic;
if opt.parallel
    out = parsim(in, 'UseFastRestart', 'on', 'ShowProgress', 'off', 'ShowSimulationManager', 'off', ...
        'TransferBaseWorkspaceVariables', 'off', 'AttachedFiles', {fullfile(here, [mdl '.slx'])});
else
    out = sim(in, 'UseFastRestart', 'on', 'ShowProgress', 'off', 'ShowSimulationManager', 'off');
end
wall_time = toc(t0);
close_system(mdl, 0);

walls = data.walls;
n = numel(runs);
clearance = zeros(n, 1); hit_tick = nan(n, 1); in_order = false(n, 1);
in_goal_end = false(n, 1); first_goal = nan(n, 1); errors = strings(n, 1);
tick_err = nan(n, 1); phase_mismatch = zeros(n, 1); vmax = zeros(n, 1);
contract = repmat(struct('ok', true, 'kind', '', 'tick', NaN, 'subgoal', '', 'excess', 0, 'dims', []), n, 1);
for i = 1:n
    o = out(i);
    if ~isempty(o.ErrorMessage), errors(i) = string(o.ErrorMessage); continue, end
    xs = values(o.sim_state); ts = o.sim_state.time;
    c = wall_clearance(xs(:, 1), xs(:, 2), walls);
    clearance(i) = min(c);
    vmax(i) = max(abs(xs(:, 3)));
    j = find(c <= 0, 1);
    if ~isempty(j), hit_tick(i) = ts(j) / T; end
    tick = values(o.tick_state);               % (K+1, 6) at t = 0, T, ..., K T
    in_order(i) = all(values(o.in_order));
    contract(i) = check_contracts(tick, values(o.tick_phase), monitor);
    in_goal_end(i) = in_goal(tick(end, 1), tick(end, 2), data);
    g = find(in_goal(tick(:, 1), tick(:, 2), data), 1);
    if ~isempty(g), first_goal(i) = g - 1; end
    if opt.compare
        py = squeeze(data.python_states(:, runs(i), :));   % (K+1, 4)
        m = min(size(py, 1), size(tick, 1));
        tick_err(i) = max(abs(tick(1:m, 1:4) - py(1:m, :)), [], 'all');
        ph = values(o.tick_phase);
        pp = data.python_phases(:, runs(i));
        m = min(numel(ph), numel(pp));
        phase_mismatch(i) = sum(ph(1:m) ~= pp(1:m));
    end
end

ok = errors == "";
summary = struct();
summary.settings = rmfield(opt, {'output', 'compare', 'parallel'});
summary.settings.runs = numel(runs);
summary.runs = n;
summary.sim_errors = sum(~ok);
summary.wall_time_s = wall_time;
summary.centre_entered_wall = sum(clearance(ok) <= 0);
summary.min_clearance_m = min(clearance(ok));
summary.clearance_resolution_m = 0.5 * opt.max_step * max(vmax(ok));  % half a step at the top speed
summary.radius_margin_m = max(min(clearance(ok)), 0);
summary.subgoal_order_violations = sum(~in_order(ok));   % runs whose sub-goal sequence is out of order (Stateflow)
c = contract(ok);
summary.contract_violations = sum(~[c.ok]);              % runs that leave the merged CORA contracts (check_contracts.m)
if any(~[c.ok])
    kinds = {c(~[c.ok]).kind};
    [u, ~, j] = unique(kinds);
    summary.contract_violation_kinds = cell2struct(num2cell(accumarray(j(:), 1)), matlab.lang.makeValidName(u), 1);
    summary.first_contract_violation_tick = min([c(~[c.ok]).tick]);
end
summary.not_in_goal_at_horizon = sum(~in_goal_end(ok));
summary.first_goal_tick = [min(first_goal(ok)), max(first_goal(ok))];
if opt.compare
    summary.max_tick_state_diff_vs_python = max(tick_err(ok));
    summary.phase_mismatches_vs_python = sum(phase_mismatch(ok));
end
summary.per_run = struct('run', num2cell(runs(:)), 'min_clearance_m', num2cell(clearance), ...
    'first_wall_tick', num2cell(hit_tick), 'in_order', num2cell(in_order), ...
    'contract_ok', num2cell([contract.ok].'), 'contract_violation', {contract.kind}.', ...
    'contract_violation_tick', num2cell([contract.tick].'), 'contract_violation_subgoal', {contract.subgoal}.', ...
    'contract_violation_excess', num2cell([contract.excess].'), ...
    'in_goal_at_horizon', num2cell(in_goal_end), 'error', cellstr(errors));
if any(~ok), fprintf(2, 'first simulation error: %s\n', errors(find(~ok, 1))); end

if ~isempty(opt.output)
    out_path = opt.output;
    if ~startsWith(out_path, filesep), out_path = fullfile(here, out_path); end
    if ~isfolder(fileparts(out_path)), mkdir(fileparts(out_path)); end
    fid = fopen(out_path, 'w'); fprintf(fid, '%s', jsonencode(summary, 'PrettyPrint', true)); fclose(fid);
end
s = rmfield(summary, 'per_run');
disp(jsonencode(s, 'PrettyPrint', true));
end

% ======================================================================================

function opt = parse_options(varargin)
p = inputParser;
p.addParameter('delay', 0);              % s, actuation latency after each tick (may exceed T, up to 10 T)
p.addParameter('jitter', 0);             % s, extra latency uniform in [0, jitter] per tick
p.addParameter('noise', [0 0 0 0]);      % uniform sensor-noise bounds on (x, y, v, theta)
p.addParameter('tau', 0);                % s, first-order actuator lag; 0 = none
p.addParameter('hyst', 0);               % m, region-rule hysteresis (two_rooms_nav_hysteresis.tree); 0 = none
p.addParameter('udist', [0 0]);          % bounds e on a control disturbance: each tick adds +-e (random signs) to u
p.addParameter('monitor', 'contract_monitor.json');   % the contracts to check conformance against
p.addParameter('runs', []);              % indices into the 204 initial states
p.addParameter('seed', 0);
p.addParameter('max_step', 2e-3);        % s, the solver's largest step (clearance resolution)
p.addParameter('output', '');
p.addParameter('compare', []);           % default: on iff no faults
p.addParameter('parallel', false);       % parsim over a local pool (Parallel Computing Toolbox)
p.parse(varargin{:});
opt = p.Results;
opt.noise = reshape(opt.noise, 1, []);
if isempty(opt.compare)
    opt.compare = opt.delay == 0 && opt.jitter == 0 && all(opt.noise == 0) && opt.tau == 0 && opt.hyst == 0 ...
        && all(opt.udist == 0);
end
end

function P = base_params(data)
P = struct();
P.T = data.control_period;
P.regions = data.regions;
for i = 1:5
    n = struct();
    for k = 1:3
        n.(sprintf('W%d', k)) = data.(sprintf('net%d_W%d', i, k));
        n.(sprintf('b%d', k)) = data.(sprintf('net%d_b%d', i, k));
    end
    P.(sprintf('net%d', i)) = n;
end
end

function v = values(logged)
% To Workspace values as (samples x width); Simulink logs column-vector signals as width x 1 x samples
v = logged.signals.values;
if ndims(v) == 3
    v = reshape(permute(v, [3 1 2]), size(v, 3), []);
end
end

function c = wall_clearance(x, y, walls)
% distance from each point to the nearest wall cell; 0 inside a wall
c = inf(size(x));
for w = 1:size(walls, 1)
    dx = max(max(walls(w, 1) - x, 0), x - walls(w, 2));
    dy = max(max(walls(w, 3) - y, 0), y - walls(w, 4));
    c = min(c, hypot(dx, dy));
end
end

function g = in_goal(x, y, data)
g = x >= data.goal_lower(1) & x <= data.goal_upper(1) & y >= data.goal_lower(2) & y <= data.goal_upper(2);
end
