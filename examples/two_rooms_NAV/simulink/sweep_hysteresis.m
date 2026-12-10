function rows = sweep_hysteresis(varargin)
%SWEEP_HYSTERESIS Does region-rule hysteresis remove the sub-goal flips that position noise causes?
%
%   rows = sweep_hysteresis()      % noise x hysteresis grid, all 204 initial states -> results/hysteresis.{json,csv}
%
% The rule is two_rooms_nav_hysteresis.tree's (verified 2026-12-06 with the same contracts). Going back to an earlier
% region needs that region's bound to hold with margin `hyst`. For each (noise, hyst) it records
% crashes, smallest clearance, sub-goal order violations and goal misses.

p = inputParser;
p.addParameter('noise', [0.05 0.10 0.20]);
p.addParameter('hyst', [0 0.05 0.10 0.20 0.40]);
p.addParameter('runs', []);
p.parse(varargin{:});
opt = p.Results;

here = fileparts(mfilename('fullpath'));
rows = struct('pos_noise', {}, 'hyst', {}, 'runs', {}, 'centre_entered_wall', {}, 'min_clearance_m', {}, ...
    'contract_violations', {}, 'subgoal_order_violations', {}, 'not_in_goal_at_horizon', {}, 'first_goal_tick', {});
for n = opt.noise
    for h = opt.hyst
        fprintf('== pos_noise = %g, hyst = %g\n', n, h);
        s = run_two_rooms_simulink('noise', [n n 0 0], 'hyst', h, 'runs', opt.runs, 'parallel', true, ...
            'output', sprintf('results/hysteresis/noise_%g_hyst_%g.json', n, h));
        rows(end + 1) = struct('pos_noise', n, 'hyst', h, 'runs', s.runs, ...
            'centre_entered_wall', s.centre_entered_wall, 'min_clearance_m', s.min_clearance_m, ...
            'contract_violations', s.contract_violations, 'subgoal_order_violations', s.subgoal_order_violations, ...
            'not_in_goal_at_horizon', s.not_in_goal_at_horizon, 'first_goal_tick', s.first_goal_tick); %#ok<AGROW>
        fid = fopen(fullfile(here, 'results', 'hysteresis.json'), 'w');
        fprintf(fid, '%s', jsonencode(rows, 'PrettyPrint', true)); fclose(fid);
        t = struct2table(rows, 'AsArray', true);
        t.first_goal_tick = cellfun(@mat2str, num2cell(vertcat(rows.first_goal_tick), 2), 'UniformOutput', false);
        writetable(t, fullfile(here, 'results', 'hysteresis.csv'));
    end
end
end
