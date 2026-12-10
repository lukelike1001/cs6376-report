function v = check_contracts(tick, phases, M)
%CHECK_CONTRACTS Does one simulated run satisfy the merged CORA contracts, as nuXmv's monitor reads them?
%
%   v = check_contracts(tick, phases, M)
%
%   tick    (K+1) x >=4 true states [x y v theta ...] at ticks 0..K
%   phases  the network the tree ran at each tick (1-based), phases(k+1) for tick k
%   M       jsondecode(fileread('contract_monitor.json')) (export_contract_monitor.py)
%
% Walks the run like the monitor in src/dsl_with_subgoal_contracts_to_nuxmv.py (contract_phase,
% contract_ticks), on the TRUE state: in sub-goal i at relative tick r, the next tick either
% crosses i's exit line (then the full 4-D state must be in the hand-off box E_i, which CORA proved
% is inside sub-goal i+1's start set, and r+1 >= a_i), or stays (then the position must be in the
% stay box for r+1 and r+1 < b_i). The last sub-goal must be in its stay boxes and, from goal tick
% g_lo on, in the goal. In addition the tree must run the network of the contract that applies
% (the monitor's guard). nuXmv checks the hand-off box on position only; here all four state
% dimensions are checked, because the next CORA contract assumes its 4-D start set.
%
% v.ok, and for the first violation: v.kind, v.tick (absolute, of the offending state), v.subgoal,
% v.excess (largest distance outside the box, per its own units), v.dims (dimensions outside).

v = struct('ok', true, 'kind', '', 'tick', NaN, 'subgoal', '', 'excess', 0, 'dims', []);
S = M.subgoals;
if iscell(S), S = [S{:}]; end
K = min(double(M.horizon_steps), size(tick, 1) - 1);

[inside, ex, dims] = in_box(tick(1, 1:4), S(1).contract.start_set);
if ~inside, v = fail(v, 'start_set', 0, S(1).name, ex, dims); return, end

ph = 1; rt = 0;
for k = 0:K - 1
    c = S(ph).contract;
    if phases(k + 1) ~= ph
        v = fail(v, sprintf('tree_runs_%s', S(phases(k + 1)).name), k, S(ph).name, NaN, []); return
    end
    nxt = tick(k + 2, 1:4);
    if S(ph).exit_dim == 0                                   % last sub-goal
        if rt >= c.goal_ticks(2)
            v = fail(v, 'contract_expired', k + 1, S(ph).name, NaN, []); return
        end
        [inside, ex, dims] = in_box(nxt(1:2), stay_box(c, rt + 1));
        if ~inside, v = fail(v, 'stay_box', k + 1, S(ph).name, ex, dims); return, end
        if rt + 1 >= c.goal_ticks(1)
            [inside, ex, dims] = in_box(nxt(1:2), struct('lower', M.goal_lower, 'upper', M.goal_upper));
            if ~inside, v = fail(v, 'goal', k + 1, S(ph).name, ex, dims); return, end
        end
        rt = rt + 1;
        continue
    end
    a = c.exit_ticks(1); b = c.exit_ticks(2);
    if nxt(S(ph).exit_dim) < S(ph).exit_bound              % crosses the exit line
        if rt + 1 < a
            v = fail(v, 'exit_early', k + 1, S(ph).name, a - (rt + 1), []); return
        end
        [inside, ex, dims] = in_box(nxt, c.exit_set);
        if ~inside, v = fail(v, 'handoff_box', k + 1, S(ph).name, ex, dims); return, end
        ph = ph + 1; rt = 0;
    else
        if rt + 1 >= b
            v = fail(v, 'exit_late', k + 1, S(ph).name, (rt + 1) - b + 1, []); return
        end
        [inside, ex, dims] = in_box(nxt(1:2), stay_box(c, rt + 1));
        if ~inside, v = fail(v, 'stay_box', k + 1, S(ph).name, ex, dims); return, end
        rt = rt + 1;
    end
end
end

function box = stay_box(c, r)
sp = c.stay_positions;
if iscell(sp), sp = [sp{:}]; end
i = find([sp.tick] == r, 1);
if isempty(i), box = struct('lower', [inf inf], 'upper', [-inf -inf]);   % no box: nothing is inside
else, box = sp(i);
end
end

function [inside, excess, dims] = in_box(x, box)
lo = reshape(box.lower, 1, []); hi = reshape(box.upper, 1, []);
e = max(max(lo - x, x - hi), 0);
excess = max(e); dims = find(e > 0); inside = isempty(dims);
end

function v = fail(v, kind, tick, subgoal, excess, dims)
v.ok = false; v.kind = kind; v.tick = tick; v.subgoal = subgoal; v.excess = excess; v.dims = dims;
end
