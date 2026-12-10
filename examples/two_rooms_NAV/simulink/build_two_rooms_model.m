function build_two_rooms_model(model_name)
%BUILD_TWO_ROOMS_MODEL Build the continuous-time Simulink model of the two-room NSBT.
%
%   build_two_rooms_model()               % writes two_rooms_nav_sim.slx next to this file
%
% The model is the closed loop the CORA contracts are about, in continuous time:
%
%   Plant            NAV's ODE  dx = v cos(th), dy = v sin(th), dv = u1, dth = u2, integrated by
%                    ode45; optional first-order actuator lag (P.tau > 0) adds two states.
%   NSBT tick        a MATLAB Function at the control period T (behind a Zero-Order Hold): the
%                    tree's Assign (region rule) and Pick (that sub-goal's network), on the
%                    sampled state plus optional sensor noise (P.noise, one row per tick).
%                    Optional hysteresis (P.hyst > 0, not in the verified tree): going back to an
%                    earlier region needs its bound to hold with margin P.hyst.
%   Actuation        the tick's control reaches the plant P.lag_ticks * T + P.delay(k) seconds
%                    after tick k (latency + jitter, P.delay(k) < T, P.lag_ticks <= 10); until then
%                    the previous control is held.
%                    A Switch with zero-crossing detection makes the hand-over exact in time.
%   Sub-goal monitor a Stateflow chart that follows the sub-goals Room 1 -> Corridor -> Doorway ->
%                    Room 2 upper -> Room 2 goal and drops to Fault on any other change, as the
%                    nuXmv monitor (contract_phase) does.
%
% With P.noise = 0, P.delay = 0, P.tau = 0 and P.hyst = 0 the model is exactly the system CORA verified
% (sample-and-hold, ideal plant), so it must agree with simulate_two_rooms.py.
%
% Workspace variables the model reads: P (struct, see run_two_rooms_simulink.m), x0 (6x1 initial
% state), T (control period), stop_time, max_step.

if nargin < 1, model_name = 'two_rooms_nav_sim'; end
here = fileparts(mfilename('fullpath'));
mdl = model_name;
if bdIsLoaded(mdl), close_system(mdl, 0); end
new_system(mdl);
load_system('simulink');
load_system('sflib');

set_param(mdl, 'Solver', 'ode45', 'RelTol', '1e-9', 'AbsTol', '1e-9', ...
    'MaxStep', 'max_step', 'StopTime', 'stop_time', 'ReturnWorkspaceOutputs', 'on', ...
    'SaveTime', 'off', 'SaveOutput', 'off', 'SaveState', 'off', 'SignalLogging', 'off', ...
    'ZeroCrossControl', 'EnableAll');

% ---------------------------------------------------------------- plant
add_block('simulink/User-Defined Functions/MATLAB Function', [mdl '/PlantDynamics'], 'Position', [520 100 640 160]);
add_block('simulink/Continuous/Integrator', [mdl '/State'], 'InitialCondition', 'x0', 'Position', [700 110 740 150]);
set_script([mdl '/PlantDynamics'], plant_code(), {'P'});

% ---------------------------------------------------------------- NSBT tick (discrete, period T)
add_block('simulink/Sources/Clock', [mdl '/Clock'], 'Position', [40 260 70 290]);
add_block('simulink/Discrete/Zero-Order Hold', [mdl '/SampleState'], 'SampleTime', 'T', 'Position', [140 110 180 150]);
add_block('simulink/Discrete/Zero-Order Hold', [mdl '/SampleTime'], 'SampleTime', 'T', 'Position', [140 190 180 230]);
add_block('simulink/User-Defined Functions/MATLAB Function', [mdl '/NSBT_Tick'], 'Position', [240 100 380 240]);
set_script([mdl '/NSBT_Tick'], nsbt_code(), {'P'});

% ---------------------------------------------------------------- actuation latency
% control = u_now once (t - t_tick) >= delay, else u_prev
add_block('simulink/Math Operations/Sum', [mdl '/SinceTick'], 'Inputs', '+--', 'Position', [300 300 330 340]);
add_block('simulink/Signal Routing/Switch', [mdl '/Actuate'], 'Criteria', 'u2 >= Threshold', ...
    'Threshold', '0', 'ZeroCross', 'on', 'Position', [420 100 460 220]);

% ---------------------------------------------------------------- sub-goal monitor (Stateflow)
add_block('sflib/Chart', [mdl '/SubgoalMonitor'], 'Position', [440 380 580 460]);
build_monitor_chart(mdl);

% ---------------------------------------------------------------- logging
add_to_workspace(mdl, 'LogState', 'sim_state', '-1', [800 60 880 90]);      % every solver step
add_to_workspace(mdl, 'LogTickState', 'tick_state', 'T', [800 170 880 200]); % at the ticks
add_to_workspace(mdl, 'LogPhase', 'tick_phase', '-1', [440 270 520 300]);
add_to_workspace(mdl, 'LogControl', 'applied_control', '-1', [520 220 600 250]);
add_to_workspace(mdl, 'LogMonitor', 'monitor_state', '-1', [640 380 720 410]);
add_to_workspace(mdl, 'LogInOrder', 'in_order', '-1', [640 430 720 460]);

% ---------------------------------------------------------------- wiring
L = @(a, b) add_line(mdl, a, b, 'autorouting', 'smart');
L('PlantDynamics/1', 'State/1');
L('State/1', 'PlantDynamics/1');
L('State/1', 'SampleState/1');
L('State/1', 'LogState/1');
L('State/1', 'LogTickState/1');
L('Clock/1', 'SampleTime/1');
L('SampleState/1', 'NSBT_Tick/1');
L('SampleTime/1', 'NSBT_Tick/2');
L('NSBT_Tick/1', 'Actuate/1');            % u_now
L('NSBT_Tick/2', 'Actuate/3');            % u_prev
L('Clock/1', 'SinceTick/1');
L('SampleTime/1', 'SinceTick/2');
L('NSBT_Tick/3', 'SinceTick/3');          % delay of this tick
L('SinceTick/1', 'Actuate/2');
L('Actuate/1', 'PlantDynamics/2');
L('Actuate/1', 'LogControl/1');
L('NSBT_Tick/4', 'SubgoalMonitor/1');     % phase
L('NSBT_Tick/4', 'LogPhase/1');
L('SubgoalMonitor/1', 'LogMonitor/1');
L('SubgoalMonitor/2', 'LogInOrder/1');

save_system(mdl, fullfile(here, [mdl '.slx']));
close_system(mdl, 0);
fprintf('wrote %s\n', fullfile(here, [mdl '.slx']));
end

% ======================================================================================

function set_script(block_path, code, params)
% set a MATLAB Function block's code and mark the named inputs as parameters
chart = find(sfroot, '-isa', 'Stateflow.EMChart', 'Path', block_path);
chart.Script = code;
for i = 1:numel(params)
    d = find(chart, '-isa', 'Stateflow.Data', 'Name', params{i});
    d.Scope = 'Parameter';
    d.Tunable = true;
end
end

function add_to_workspace(mdl, name, var, sample_time, pos)
add_block('simulink/Sinks/To Workspace', [mdl '/' name], 'VariableName', var, ...
    'SaveFormat', 'Structure With Time', 'SampleTime', sample_time, 'MaxDataPoints', 'inf', 'Position', pos);
end

function code = plant_code()
code = strjoin({
    'function ds = PlantDynamics(s, u, P)'
    '% NAV dynamics; states 5:6 are the controls after an optional first-order actuator lag.'
    'ds = zeros(6, 1);'
    'if P.tau > 0'
    '    ue = s(5:6);'
    '    ds(5:6) = (u - ue) / P.tau;'
    'else'
    '    ue = u;'
    'end'
    'ds(1) = s(3) * cos(s(4));'
    'ds(2) = s(3) * sin(s(4));'
    'ds(3) = ue(1);'
    'ds(4) = ue(2);'
    }, newline);
end

function code = nsbt_code()
code = strjoin({
    'function [u_now, u_prev, delay, phase] = NSBT_Tick(s, t, P)'
    '% One tick of two_rooms_nav.tree: Assign (region rule) then Pick (that sub-goal''s network).'
    'persistent hist last_phase'
    '% hist(:, j) is the control computed j-1 ticks ago (zeros before the first tick)'
    'if isempty(hist), hist = zeros(2, 12); last_phase = 1; end'
    'k = min(round(t / P.T) + 1, size(P.noise, 1));'
    'meas = s(1:4) + P.noise(k, :).'';'
    '% Assign: the first region whose bounds hold; the last region has none.'
    '% With hysteresis (P.hyst > 0) a region before the current one must hold with margin P.hyst.'
    'phase = size(P.regions, 1);'
    'for i = 1:size(P.regions, 1)'
    '    margin = P.hyst * (i < last_phase);'
    '    if meas(1) >= P.regions(i, 1) + margin && meas(2) >= P.regions(i, 2) + margin'
    '        phase = i;'
    '        break'
    '    end'
    'end'
    '% Pick: that sub-goal''s network'
    'switch phase'
    '    case 1, n = P.net1;'
    '    case 2, n = P.net2;'
    '    case 3, n = P.net3;'
    '    case 4, n = P.net4;'
    '    otherwise, n = P.net5;'
    'end'
    'h = max(n.W1 * meas + n.b1, 0);'
    'h = max(n.W2 * h + n.b2, 0);'
    'u = tanh(n.W3 * h + n.b3);'
    '% optional control disturbance (the CORA contracts with control_disturbance allow any |w| <= e)'
    'u = u + P.udist(k, :).'';'
    'last_phase = phase;'
    '% Latency of P.lag_ticks whole ticks plus P.delay(k) < T: the control computed P.lag_ticks'
    '% ticks ago takes over P.delay(k) after this tick; until then the one before it is held.'
    'hist = [u, hist(:, 1:end - 1)];'
    'm = min(max(round(P.lag_ticks), 0), size(hist, 2) - 2);'
    'u_now = hist(:, m + 1);'
    'u_prev = hist(:, m + 2);'
    'delay = P.delay(k);'
    }, newline);
end

function build_monitor_chart(mdl)
ch = find(sfroot, '-isa', 'Stateflow.Chart', 'Path', [mdl '/SubgoalMonitor']);
ch.ActionLanguage = 'MATLAB';

d = Stateflow.Data(ch); d.Name = 'phase'; d.Scope = 'Input'; d.DataType = 'double';
d = Stateflow.Data(ch); d.Name = 'mon_state'; d.Scope = 'Output'; d.DataType = 'double';
d = Stateflow.Data(ch); d.Name = 'in_order'; d.Scope = 'Output'; d.DataType = 'boolean';

names = {'Room1', 'Corridor', 'Doorway', 'Room2Upper', 'Room2Goal'};
n = numel(names);
S = cell(1, n);
for k = 1:n
    S{k} = Stateflow.State(ch);
    S{k}.Name = names{k};
    S{k}.LabelString = sprintf('%s\nentry: mon_state = %d; in_order = true;', names{k}, k);
    S{k}.Position = [30 + 170 * (k - 1), 40, 140, 70];
end
F = Stateflow.State(ch);
F.LabelString = sprintf('Fault\nentry: mon_state = 0; in_order = false;');
F.Position = [30 + 170 * 2, 220, 140, 70];

t = Stateflow.Transition(ch);
t.Destination = S{1};
t.DestinationOClock = 0;
t.SourceEndpoint = t.DestinationEndpoint - [0 30];
t.Midpoint = t.DestinationEndpoint - [0 15];

for k = 1:n
    if k < n
        t = Stateflow.Transition(ch);
        t.Source = S{k}; t.Destination = S{k + 1};
        t.SourceOClock = 3; t.DestinationOClock = 9;
        t.LabelString = sprintf('[phase == %d]', k + 1);
        t = Stateflow.Transition(ch);
        t.Source = S{k}; t.Destination = F;
        t.SourceOClock = 6; t.DestinationOClock = 12;
        t.LabelString = sprintf('[phase ~= %d && phase ~= %d]', k, k + 1);
    else
        t = Stateflow.Transition(ch);
        t.Source = S{k}; t.Destination = F;
        t.SourceOClock = 6; t.DestinationOClock = 12;
        t.LabelString = sprintf('[phase ~= %d]', k);
    end
end
end
