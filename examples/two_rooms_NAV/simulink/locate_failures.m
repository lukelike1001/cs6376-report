function report = locate_failures()
%LOCATE_FAILURES Where on the map the first failures of the fault sweep happen, and a figure.
%
% Re-runs (same seeds as the sweep) the settings where something first broke:
%   tau = 1.0 s          actuator lag: centre enters a wall, sub-goal order, goal
%   pos_noise = 0.04 m   first sub-goal order violation
%   pos_noise = 0.05 m   sub-goal order violations
% and the ideal model, then records for each failing run where the centre first enters a wall and
% every tick where the tree's sub-goal changes other than to the next one. Writes
% results/failures.json and results/two_rooms_failures.png.

here = fileparts(mfilename('fullpath'));
data = load(fullfile(here, 'two_rooms_simulink_data.mat'));
T = data.control_period;
names = cellstr(data.phase_names);

cases = {
    'tau_1.0',        {'tau', 1.0}
    'pos_noise_0.04', {'noise', [0.04 0.04 0 0]}
    'pos_noise_0.05', {'noise', [0.05 0.05 0 0]}
    };

[~, ideal] = run_two_rooms_simulink('parallel', true);
report = struct();
for c = 1:size(cases, 1)
    [s, out] = run_two_rooms_simulink(cases{c, 2}{:}, 'parallel', true);
    runs = [s.per_run.run];
    fails = struct('run', {}, 'wall', {}, 'flips', {}, 'in_goal_at_horizon', {});
    for i = 1:numel(out)
        pr = s.per_run(i);
        ph = values(out(i).tick_phase);
        tick = values(out(i).tick_state);
        flips = struct('tick', {}, 'from', {}, 'to', {}, 'x', {}, 'y', {});
        for k = 2:numel(ph)
            if ph(k) ~= ph(k - 1) && ph(k) ~= ph(k - 1) + 1
                flips(end + 1) = struct('tick', k - 1, 'from', names{ph(k - 1)}, 'to', names{ph(k)}, ...
                    'x', tick(k, 1), 'y', tick(k, 2)); %#ok<AGROW>
            end
        end
        wall = [];
        if ~isnan(pr.first_wall_tick)
            xs = values(out(i).sim_state); ts = out(i).sim_state.time;
            j = find(ts / T >= pr.first_wall_tick, 1);
            wall = struct('time_s', ts(j), 'tick', ts(j) / T, 'x', xs(j, 1), 'y', xs(j, 2), ...
                'phase', names{ph(min(floor(ts(j) / T) + 1, numel(ph)))});
        end
        if ~isempty(flips) || ~isempty(wall) || ~pr.in_goal_at_horizon
            fails(end + 1) = struct('run', runs(i), 'wall', wall, 'flips', flips, ...
                'in_goal_at_horizon', pr.in_goal_at_horizon); %#ok<AGROW>
        end
    end
    report.(matlab.lang.makeValidName(cases{c, 1})) = struct('summary', rmfield(s, 'per_run'), 'failures', fails);
    outs.(matlab.lang.makeValidName(cases{c, 1})) = out;
end

res_dir = fullfile(here, 'results');
if ~isfolder(res_dir), mkdir(res_dir); end
fid = fopen(fullfile(res_dir, 'failures.json'), 'w');
fprintf(fid, '%s', jsonencode(report, 'PrettyPrint', true)); fclose(fid);
plot_failures(data, ideal, outs, report, fullfile(res_dir, 'two_rooms_failures.png'));
end

% ======================================================================================

function plot_failures(data, ideal, outs, report, png)
f = figure('Visible', 'off', 'Position', [100 100 1500 560]);
try, f.Theme = 'light'; catch, end      % R2025 defaults to the desktop's (dark) theme
set(f, 'Color', 'w');
titles = {'Ideal (what CORA verified)', 'Actuator lag \tau = 1.0 s', 'Position noise \pm5 cm'};
keys = {'', 'tau_1_0', 'pos_noise_0_05'};
for p = 1:3
    ax = subplot(1, 3, p); hold(ax, 'on'); axis(ax, 'equal');
    set(ax, 'Color', 'w');
    for b = data.free_space.'
        rectangle(ax, 'Position', [b(1) b(3) b(2) - b(1) b(4) - b(3)], 'FaceColor', 'w', 'EdgeColor', 'none');
    end
    for w = 1:size(data.walls, 1)
        b = data.walls(w, :);
        rectangle(ax, 'Position', [b(1) b(3) b(2) - b(1) b(4) - b(3)], 'FaceColor', [0.93 0.55 0.55], 'EdgeColor', 'none');
    end
    g = [data.goal_lower(:); data.goal_upper(:)];
    rectangle(ax, 'Position', [g(1) g(2) g(3) - g(1) g(4) - g(2)], 'FaceColor', [0.45 0.75 0.45], 'EdgeColor', 'k');
    if p == 1
        o = ideal;
    else
        o = outs.(keys{p});
    end
    for i = 1:numel(o)
        xs = values(o(i).sim_state);
        plot(ax, xs(:, 1), xs(:, 2), '-', 'Color', [0.35 0.35 0.35 0.25], 'LineWidth', 0.5);
    end
    if p > 1
        fl = report.(keys{p}).failures;
        for i = 1:numel(fl)
            xs = values(o(fl(i).run).sim_state);    % the 204 runs are simulated in order
            plot(ax, xs(:, 1), xs(:, 2), '-', 'Color', [0.1 0.3 0.9], 'LineWidth', 1.2);
            for k = 1:numel(fl(i).flips)
                plot(ax, fl(i).flips(k).x, fl(i).flips(k).y, 'o', 'MarkerSize', 7, 'MarkerEdgeColor', [0.9 0.5 0], 'LineWidth', 1.5);
            end
            if ~isempty(fl(i).wall)
                plot(ax, fl(i).wall.x, fl(i).wall.y, 'kx', 'MarkerSize', 12, 'LineWidth', 2.5);
            end
        end
    end
    xlim(ax, [1 11.7]); ylim(ax, [0.6 12.4]);
    title(ax, titles{p}); xlabel(ax, 'x (m)'); ylabel(ax, 'y (m)'); box(ax, 'on');
end
annotation(f, 'textbox', [0.02 0.0 0.96 0.05], 'EdgeColor', 'none', 'HorizontalAlignment', 'center', 'String', ...
    'grey: all 204 runs;  blue: failing runs;  orange circles: tick where the tree''s sub-goal changes out of order;  black x: centre enters a wall');
exportgraphics(f, png, 'Resolution', 150);
close(f);
end

function v = values(logged)
v = logged.signals.values;
if ndims(v) == 3
    v = reshape(permute(v, [3 1 2]), size(v, 3), []);
end
end
