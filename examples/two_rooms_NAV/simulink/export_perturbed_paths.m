function export_perturbed_paths(varargin)
%EXPORT_PERTURBED_PATHS Simulink trajectories of a few runs under each fault, for plot_perturbed_legs.py.
%
%   export_perturbed_paths()        % -> results/perturbed_paths.json
%
% For each setting below it simulates the same runs (the 4 corners of the initial set and 8 random
% initial states) and writes, per run, the position at every 5th solver step, the network the tree
% ran at that time (1-based), the first point where the centre is in a wall (if any), and the first
% contract violation (check_contracts.m against the nominal contracts).

p = inputParser;
p.addParameter('runs', 1:12);
p.parse(varargin{:});
runs = p.Results.runs;

settings = { ...
    'Ideal (verified model)',            {}; ...
    'Latency 0.3 s',                     {'delay', 0.3}; ...
    'Latency 0.6 s',                     {'delay', 0.6}; ...
    'Actuator lag \tau = 0.5 s',         {'tau', 0.5}; ...
    'Position noise \pm10 cm',           {'noise', [0.1 0.1 0 0]}; ...
    'Control disturbance \pm0.25',       {'udist', [0.25 0.25]}};

here = fileparts(mfilename('fullpath'));
data = load(fullfile(here, 'two_rooms_simulink_data.mat'));
T = data.control_period;
out = struct('label', {}, 'runs', {});
for s = 1:size(settings, 1)
    fprintf('== %s\n', settings{s, 1});
    [~, o] = run_two_rooms_simulink(settings{s, 2}{:}, 'runs', runs, 'compare', false);
    paths = struct('x', {}, 'y', {}, 'phase', {}, 'crash', {}, 'contract_violation', {});
    for i = 1:numel(o)
        xs = values(o(i).sim_state); ts = o(i).sim_state.time;
        ph = values(o(i).tick_phase);
        k = min(floor(ts / T + 1e-9) + 1, numel(ph));
        keep = unique([1:5:numel(ts), numel(ts)]);
        c = clearance(xs(:, 1), xs(:, 2), data.walls);
        j = find(c <= 0, 1);
        crash = [];
        if ~isempty(j), crash = [xs(j, 1), xs(j, 2), ts(j)]; end
        tick = values(o(i).tick_state);
        v = check_contracts(tick, ph, jsondecode(fileread(fullfile(here, 'contract_monitor.json'))));
        viol = [];
        if ~v.ok, viol = [tick(v.tick + 1, 1), tick(v.tick + 1, 2), v.tick]; end
        paths(i) = struct('x', xs(keep, 1)', 'y', xs(keep, 2)', 'phase', ph(k(keep))', ...
            'crash', crash, 'contract_violation', viol); %#ok<AGROW>
    end
    out(s) = struct('label', settings{s, 1}, 'runs', paths); %#ok<AGROW>
end
fid = fopen(fullfile(here, 'results', 'perturbed_paths.json'), 'w');
fprintf(fid, '%s', jsonencode(out));
fclose(fid);
fprintf('wrote results/perturbed_paths.json\n');
end

function v = values(logged)
v = logged.signals.values;
if ndims(v) == 3
    v = reshape(permute(v, [3 1 2]), size(v, 3), []);
end
end

function c = clearance(x, y, walls)
c = inf(size(x));
for w = 1:size(walls, 1)
    dx = max(max(walls(w, 1) - x, 0), x - walls(w, 2));
    dy = max(max(walls(w, 3) - y, 0), y - walls(w, 4));
    c = min(c, hypot(dx, dy));
end
end
