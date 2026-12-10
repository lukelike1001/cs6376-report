function rows = sweep_two_rooms_faults(varargin)
%SWEEP_TWO_ROOMS_FAULTS Relax one assumption of the CORA contracts at a time and record what breaks.
%
%   rows = sweep_two_rooms_faults()                 % every family below, all 204 initial states
%   rows = sweep_two_rooms_faults('families', {'delay', 'tau'}, 'runs', 1:50)
%
% Families (each varies one assumption; the others stay ideal):
%   delay        fixed actuation latency after every tick (s)
%   jitter       latency uniform in [0, J] per tick (s)
%   pos_noise    uniform sensor noise on x and y, bound in m
%   head_noise   uniform sensor noise on theta, bound in rad
%   tau          first-order actuator lag (s)
%   udist        control disturbance: each tick adds +-e (random signs) to u1 and u2; the CORA
%                contracts with control_disturbance [e e] allow any such disturbance (not in the
%                default families)
%
% For each setting it records, over all runs: how many runs' centres enter a wall, the smallest
% clearance (= the largest robot radius that never touches a wall), sub-goal order violations and
% runs not in the goal at the horizon, and how many runs leave the merged CORA contracts (and how).
% Writes results/<tag>.json and results/<tag>.csv.

p = inputParser;
p.addParameter('families', {'delay', 'jitter', 'pos_noise', 'head_noise', 'tau'});
p.addParameter('runs', []);
p.addParameter('parallel', true);
p.addParameter('values', struct());      % override a family's values, e.g. struct('tau', 0.6:0.1:0.9)
p.addParameter('tag', 'sweep');          % results/<tag>.{json,csv}
p.addParameter('monitor', 'contract_monitor.json');   % the contracts conformance is checked against
p.parse(varargin{:});
opt = p.Results;

grid = struct( ...
    'delay',      [0.02 0.05 0.10 0.15 0.19], ...
    'jitter',     [0.05 0.10 0.15 0.19], ...
    'pos_noise',  [0.01 0.02 0.05 0.10 0.20], ...
    'head_noise', [0.02 0.05 0.10 0.20], ...
    'tau',        [0.05 0.10 0.20 0.50 1.00], ...
    'udist',      [0.001 0.005 0.01 0.02 0.05 0.1 0.25 0.5]);

for f = fieldnames(opt.values)'
    grid.(f{1}) = opt.values.(f{1});
end

here = fileparts(mfilename('fullpath'));
rows = struct('family', {}, 'value', {}, 'runs', {}, 'centre_entered_wall', {}, 'min_clearance_m', {}, ...
    'contract_violations', {}, 'first_contract_violation_tick', {}, 'contract_violation_kinds', {}, ...
    'subgoal_order_violations', {}, 'not_in_goal_at_horizon', {}, 'first_goal_tick', {}, 'sim_errors', {});
for f = 1:numel(opt.families)
    family = opt.families{f};
    for value = grid.(family)
        args = {'runs', opt.runs, 'parallel', opt.parallel, 'monitor', opt.monitor, ...
            'output', sprintf('results/%s/%s_%g.json', opt.tag, family, value)};
        switch family
            case 'delay',      args = [args, {'delay', value}];
            case 'jitter',     args = [args, {'jitter', value}];
            case 'pos_noise',  args = [args, {'noise', [value value 0 0]}];
            case 'head_noise', args = [args, {'noise', [0 0 0 value]}];
            case 'tau',        args = [args, {'tau', value}];
            case 'udist',      args = [args, {'udist', [value value]}];
        end
        fprintf('== %s = %g\n', family, value);
        s = run_two_rooms_simulink(args{:});
        rows(end + 1) = struct('family', family, 'value', value, 'runs', s.runs, ...
            'centre_entered_wall', s.centre_entered_wall, 'min_clearance_m', s.min_clearance_m, ...
            'contract_violations', s.contract_violations, ...
            'first_contract_violation_tick', field_or(s, 'first_contract_violation_tick', NaN), ...
            'contract_violation_kinds', kinds_string(s), ...
            'subgoal_order_violations', s.subgoal_order_violations, ...
            'not_in_goal_at_horizon', s.not_in_goal_at_horizon, 'first_goal_tick', s.first_goal_tick, ...
            'sim_errors', s.sim_errors); %#ok<AGROW>
        save_rows(rows, here, opt.tag);
    end
end
end

function save_rows(rows, here, tag)
out = fullfile(here, 'results');
if ~isfolder(out), mkdir(out); end
fid = fopen(fullfile(out, [tag '.json']), 'w'); fprintf(fid, '%s', jsonencode(rows, 'PrettyPrint', true)); fclose(fid);
t = struct2table(rows, 'AsArray', true);
t.first_goal_tick = cellfun(@(g) mat2str(g), num2cell(vertcat(rows.first_goal_tick), 2), 'UniformOutput', false);
writetable(t, fullfile(out, [tag '.csv']));
end

function v = field_or(s, name, default)
if isfield(s, name), v = s.(name); else, v = default; end
end

function k = kinds_string(s)
% e.g. 'handoff_box:12 stay_box:3'
k = '';
if isfield(s, 'contract_violation_kinds')
    f = fieldnames(s.contract_violation_kinds);
    k = strjoin(cellfun(@(n) sprintf('%s:%d', n, s.contract_violation_kinds.(n)), f, 'UniformOutput', false), ' ');
end
end
