function P = plot_joint_ticks(varargin)
%PLOT_JOINT_TICKS  Tick-model parameters estimated jointly with the choice of the DD-SINDy model.
%
%   P = plot_joint_ticks()                          % every set of parameters run_joint.py has written
%   P = plot_joint_ticks('label', 'six')            % one set: six, four, screen or custom (run_joint.py --free)
%   P = plot_joint_ticks('folder', 'C:\path\to\results', 'visible', 'on')
%
% Figure (in <folder>/matlab_figures), one per set of parameters:
%   ticks_joint_selection_<label>
%       (a) the 15 best candidates: CV RMSE with the published ticks and with tick parameters estimated inside
%           the outer loop; (b) the CV RMSE of the main analysis's selected model over a grid of two tick
%           parameters; (c) a small step of one parameter: the score, and the correlation of the simulated adult
%           driver with the published one; (d) the nested comparison by outer fold: sequential choice, the same
%           model calibrated afterwards, and the joint choice; (e) the one-origin validation forecasts
% Reads results/figure_data/ticks_joint_<label>_candidates, _approaches, _validation, _nested and
% ticks_joint_landscape, ticks_joint_steps (written by run_joint.py).
opt = lyme_options(struct('folder', '', 'outdir', '', 'visible', 'off', 'dpi', 200, 'label', ''), varargin);
P = struct();
labels_ = {'six', 'four', 'screen', 'custom'};
if ~isempty(opt.label), labels_ = {opt.label}; end
found = false;
for i = 1:numel(labels_)
    if exist(fullfile(opt.folder, 'figure_data', ['ticks_joint_' labels_{i} '_candidates.csv']), 'file')
        P.(labels_{i}) = one_figure(opt, labels_{i});
        found = true;
    end
end
if ~found
    warning('lyme:joint', 'no ticks_joint_<label>_candidates.csv: run run_joint.py first');
end
end


function P = one_figure(opt, label)
C = lyme_style();
pre = ['ticks_joint_' label '_'];
cand = lyme_read(opt.folder, [pre 'candidates']);
ap = lyme_read(opt.folder, [pre 'approaches']);
val = lyme_read(opt.folder, [pre 'validation']);
has = @(n) exist(fullfile(opt.folder, 'figure_data', [n '.csv']), 'file') == 2;
P = struct('candidates', cand, 'approaches', ap, 'validation', val);
f = figure('Visible', opt.visible, 'Position', [30 30 1700 1000]);
appcol = struct('sequential', C.acc, 'select', C.acc4, 'joint', C.acc2);

% (a) the best candidates
ax = subplot(2, 3, 1); hold(ax, 'on');
[~, o] = sort(cand.cv_rmse);
o = o(1:min(15, numel(o)));
o = flipud(o(:));
labels = cell(numel(o), 1);
for i = 1:numel(o)
    k = o(i);
    plot([cand.cv_rmse_published(k) cand.cv_rmse(k)], [i i], '-', 'Color', [0.8 0.8 0.8], 'LineWidth', 2);
    plot(cand.cv_rmse_published(k), i, 'd', 'Color', C.grey, 'MarkerFaceColor', C.grey, 'MarkerSize', 6);
    if strcmp(cand.stage{k}, 'swarm and grid')
        plot(cand.cv_rmse(k), i, 'o', 'Color', C.acc2, 'MarkerFaceColor', C.acc2, 'MarkerSize', 7);
    end
    labels{i} = short_model(cand.model{k});
    if truthy(cand.selected(k)), labels{i} = [labels{i} ' (chosen)']; end
end
h1 = plot(NaN, NaN, 'd', 'Color', C.grey, 'MarkerFaceColor', C.grey);
h2 = plot(NaN, NaN, 'o', 'Color', C.acc2, 'MarkerFaceColor', C.acc2);
set(ax, 'YTick', 1:numel(o), 'YTickLabel', labels, 'FontSize', 8, 'YLim', [0.3 numel(o) + 0.7]);
legend([h1 h2], {'published ticks', 'tick parameters estimated with the model'}, 'Location', 'southoutside', ...
       'Orientation', 'horizontal', 'FontSize', 7, 'Interpreter', 'none');      % below the axes: no row hidden
xlabel('CV RMSE, development (cases per month)'); title(sprintf('(a) The 15 best candidates, joint choice (%s)', label));
grid on; box on;

% (b) the CV landscape
ax = subplot(2, 3, 2); hold(ax, 'on');
if has('ticks_joint_landscape')
    L = lyme_read(opt.folder, 'ticks_joint_landscape');
    u1 = unique(L.u_1); u2 = unique(L.u_2);
    Z = NaN(numel(u2), numel(u1));
    for k = 1:numel(L.cv_rmse)
        Z(u2 == L.u_2(k), u1 == L.u_1(k)) = L.cv_rmse(k);
    end
    s = sort(Z(isfinite(Z)));
    hi = s(max(1, round(0.98*numel(s))));
    imagesc(u1, u2, min(Z, hi)); set(ax, 'YDir', 'normal');
    colormap(ax, flipud(viridis_like(64))); cb = colorbar(ax); ylabel(cb, 'CV RMSE (cases per month)');
    v1 = arrayfun(@(u) L.value_1(find(L.u_1 == u, 1)), u1);
    v2 = arrayfun(@(u) L.value_2(find(L.u_2 == u, 1)), u2);
    k1 = round(linspace(1, numel(u1), 5)); k2 = round(linspace(1, numel(u2), 5));
    set(ax, 'XTick', u1(k1), 'XTickLabel', arrayfun(@(v) sprintf('%.4g', v), v1(k1), 'UniformOutput', false), ...
            'YTick', u2(k2), 'YTickLabel', arrayfun(@(v) sprintf('%.3g', v), v2(k2), 'UniformOutput', false), 'FontSize', 8);
    if has('tick_calibration')
        tc = lyme_read(opt.folder, 'tick_calibration');
        i1 = find(strcmp(tc.parameter, L.parameter_1{1})); i2 = find(strcmp(tc.parameter, L.parameter_2{1}));
        if ~isempty(i1) && ~isempty(i2)
            plot(tc.u_published(i1), tc.u_published(i2), 'd', 'MarkerFaceColor', 'w', 'Color', C.ink, 'MarkerSize', 9);
            plot(tc.u_estimate(i1), tc.u_estimate(i2), 'p', 'MarkerFaceColor', 'w', 'Color', C.ink, 'MarkerSize', 13);
            legend({'published', 'calibrated after the choice'}, 'Location', 'southoutside', ...
                   'Orientation', 'horizontal', 'FontSize', 7);           % below the axes: the map stays whole
        end
    end
    axis(ax, [min(u1) - 0.02, max(u1) + 0.02, min(u2) - 0.02, max(u2) + 0.02]);
    xlabel(L.parameter_1{1}, 'Interpreter', 'none'); ylabel(L.parameter_2{1}, 'Interpreter', 'none');
    P.landscape = L;
end
title('(b) What the swarm minimises: CV RMSE of the selected model'); box on;

% (c) small steps of one parameter (a second axes on the right: MATLAB and Octave, which has no yyaxis)
ax = subplot(2, 3, 3); hold(ax, 'on');
if has('ticks_joint_steps')
    T = lyme_read(opt.folder, 'ticks_joint_steps');
    names = unique_stable(T.parameter);
    cols = {C.acc, C.acc2, C.acc3, C.acc4, C.grey, C.ink};
    ax2 = axes('Position', get(ax, 'Position'), 'Color', 'none', 'YAxisLocation', 'right', 'XScale', 'log', ...
               'XTickLabel', {}, 'Box', 'off', 'FontSize', 8);
    hold(ax2, 'on');
    hl = []; lab = {};
    for j = 1:numel(names)
        m = strcmp(T.parameter, names{j}) & T.step > 0;
        cj = cols{1 + mod(j - 1, numel(cols))};
        hl(end + 1) = plot(ax, 100*T.step(m), T.cv_rmse(m), '-o', 'Color', cj, 'MarkerFaceColor', cj, ...
                           'MarkerSize', 3.5, 'LineWidth', 1.3); %#ok<AGROW>
        lab{end + 1} = sprintf('%s: CV RMSE', names{j}); %#ok<AGROW>
        if strcmp(names{j}, 'D4_a') && isfield(T, 'Na_daily_corr')        % D3_a leaves it at 1
            plot(ax2, 100*T.step(m), T.Na_daily_corr(m), '--', 'Color', cj, 'LineWidth', 1.1);
            hl(end + 1) = plot(ax, NaN, NaN, '--', 'Color', cj, 'LineWidth', 1.1); %#ok<AGROW>
            lab{end + 1} = sprintf('%s: correlation of the adult driver (right axis)', names{j}); %#ok<AGROW>
        end
    end
    set(ax, 'XScale', 'log', 'FontSize', 8, 'XTick', [0.01 0.1 1 10 100], ...
            'XTickLabel', {'0.01', '0.1', '1', '10', '100'});      % plain labels in MATLAB and Octave
    xl_ = get(ax, 'XLim');
    % the curves in the lower 55% of both axes, the legend above them
    cv_ = T.cv_rmse(isfinite(T.cv_rmse));
    lo_ = min(cv_) - 0.1*(max(cv_) - min(cv_));
    set(ax, 'YLim', [lo_, lo_ + (max(cv_) - lo_)/0.55]);
    set(ax2, 'XLim', xl_, 'YLim', [-0.05, 1.05/0.55 - 0.05], 'YTick', 0:0.2:1);
    ylabel(ax2, 'correlation of the daily driver with the published one');
    ylabel(ax, 'CV RMSE'); xlabel(ax, 'step (% of the published value, log scale)');
    legend(ax, hl, lab, 'Location', 'northwest', 'FontSize', 6.3, 'Interpreter', 'none');
    P.steps = T;
end
title(ax, '(c) A small step of one parameter changes the score'); grid(ax, 'on'); box(ax, 'on');

% (d) the nested comparison by outer fold
ax = subplot(2, 3, 4); hold(ax, 'on');
if has([pre 'nested'])
    N = lyme_read(opt.folder, [pre 'nested']);
    x = 1:numel(N.fold);
    series = {'rmse_sequential', 'rmse_select_then_calibrate', 'rmse_joint'};
    names = {'sequential (published ticks)', 'select, then calibrate', 'joint'};
    keys = {'sequential', 'select', 'joint'};
    shown = {};
    for j = 1:3
        if isfield(N, series{j})
            bar(x + (j - 2)*0.27, N.(series{j}), 0.27, 'FaceColor', appcol.(keys{j}), 'EdgeColor', 'none');
            shown{end + 1} = names{j}; %#ok<AGROW>
        end
    end
    lbl = cell(numel(x), 1);
    for k = 1:numel(x)
        b = strsplit(N.block{k}, ' - ');
        lbl{k} = sprintf('%s: %s', b{1}, short_model(N.joint_model{k}));
    end
    legend(shown, 'Location', 'northwest', 'FontSize', 7, 'Interpreter', 'none');
    ylabel('RMSE of the outer block');
    top_ = 0;
    for j = 1:3
        if isfield(N, series{j}), top_ = max(top_, max(N.(series{j}))); end
    end
    set(ax, 'XLim', [0.4 numel(x) + 0.6], 'YLim', [0, top_/0.62]);             % the bars below the legend
    pos = get(ax, 'Position');
    set(ax, 'Position', [pos(1), pos(2) + 0.09, pos(3), pos(4) - 0.09]);    % room for the labels
    lyme_rotated_labels(ax, x, lbl, 7);
    P.nested = N;
else
    text(0.5, 0.5, sprintf('nested comparison not run yet\n(run_joint.py --part nested)'), 'Units', 'normalized', ...
         'HorizontalAlignment', 'center', 'Color', C.grey, 'Parent', ax);
    set(ax, 'XTick', [], 'YTick', []);
end
title('(d) Nested comparison (labels: model chosen jointly)'); grid on; box on;

% (e) validation forecasts from one origin
ax = subplot(2, 3, [5 6]); hold(ax, 'on');
one = lyme_pick(val, strcmp(val.kind, 'one origin'));
names = unique_stable(one.approach);
first = strcmp(one.approach, names{1});
plot(one.dn(first), one.observed(first), 'o', 'Color', C.ink, 'MarkerFaceColor', C.ink, 'MarkerSize', 3.5);
lab = {'observed'};
for j = 1:numel(names)
    m = strcmp(one.approach, names{j});
    key = strtok(names{j}, ' ,'); if ~isfield(appcol, key), key = 'joint'; end
    plot(one.dn(m), one.mu(m), '-', 'Color', appcol.(key), 'LineWidth', 1.8);
    k = find(strcmp(ap.approach, names{j}), 1);
    lab{end + 1} = sprintf('%s: %s (validation RMSE %.1f)', names{j}, short_model(ap.model{k}), ...
                           ap.validation_rmse_one_origin(k)); %#ok<AGROW>
end
legend(lab, 'Location', 'northwest', 'FontSize', 7.5, 'Interpreter', 'none');
datetick(ax, 'x', 'yyyy-mm', 'keeplimits'); ylabel('cases per month');
title('(e) Validation forecasts from one origin'); grid on; box on;
lyme_suptitle(f, sprintf('Tick-model parameters estimated jointly with the choice of the DD-SINDy model (%s)', label));
lyme_save(f, opt.outdir, ['ticks_joint_selection_' label], opt.dpi);
close(f);
end


function s = short_model(m)
s = strrep(m, 'climate', 'cl');
s = strrep(strrep(s, ' | degree-day', ', dd'), ' | calendar', ', cal');
s = strrep(s, 'M0 (season only)', 'M0');
end


function b = truthy(v)
% True/False read from the CSV (strings, or numbers 1/0)
if iscell(v)
    b = strcmpi(v, 'true') | strcmp(v, '1');
else
    b = logical(v);
end
end


function u = unique_stable(c)
% the distinct strings of a cell array, in order of first appearance (MATLAB and Octave)
u = {};
for k = 1:numel(c)
    if ~any(strcmp(u, c{k})), u{end + 1} = c{k}; end %#ok<AGROW>
end
end


function c = viridis_like(n)
% a perceptually ordered colour map from dark blue to yellow (parula is MATLAB only, viridis Octave only)
k = [0.267 0.005 0.329; 0.283 0.141 0.458; 0.254 0.265 0.530; 0.207 0.372 0.553; 0.164 0.471 0.558;
     0.128 0.567 0.551; 0.135 0.659 0.518; 0.267 0.749 0.441; 0.478 0.821 0.318; 0.741 0.873 0.150;
     0.993 0.906 0.144];
c = interp1(linspace(0, 1, size(k, 1)), k, linspace(0, 1, n));
end
