function P = plot_memory_window(varargin)
%PLOT_MEMORY_WINDOW  How far back the kernels reach: the memory-window check (checks.window_check).
%
%   P = plot_memory_window()
%   P = plot_memory_window('folder', 'C:\path\to\results', 'visible', 'on')
%
% Figures (in <folder>/matlab_figures):
%   ddsindy_memory_window            CV, nested and validation RMSE against the memory window on each lag
%                                    axis, and the fitted kernels of every window (degree-day, calendar)
%   ddsindy_memory_window_forecasts  the nested and the one-origin validation forecasts of every window
% Reads results/figure_data/ddsindy_window_check, ddsindy_window_kernels, ddsindy_window_forecasts
% (written by run_all.py, or run_window.py on a finished run).  The selected mechanisms are refitted
% with the window fixed at each length and the other settings re-searched, on the same fitted and CV
% months as the selection; "nested" fixes the window and re-chooses the other settings inside every
% outer fold.
opt = lyme_options(struct('folder', '', 'outdir', '', 'visible', 'off', 'dpi', 200), varargin);
P = struct();
if ~exist(fullfile(opt.folder, 'figure_data', 'ddsindy_window_check.csv'), 'file')
    warning('lyme:window', 'ddsindy_window_check.csv missing: run run_all.py or run_window.py first');
    return
end
C = lyme_style();
W = lyme_read(opt.folder, 'ddsindy_window_check');
K = lyme_read(opt.folder, 'ddsindy_window_kernels');
F = lyme_read(opt.folder, 'ddsindy_window_forecasts');
obs = lyme_read(opt.folder, 'observed');
I = lyme_info(opt.folder);
P.window_check = W; P.kernels = K; P.forecasts = F;
axes_ = {'degree-day', 'calendar'};
axes_ = axes_(cellfun(@(a) any(strcmp(W.axis, a)), axes_));
drivers = unique_stable(K.driver);

% ---- errors against the window, and the kernels ---------------------------------------------------------------
f = figure('Visible', opt.visible, 'Position', [40 40 1500 1150]);
letter = 'abcdefghijklmnop'; li = 1;
for i = 1:numel(axes_)
    ax = subplot(1 + numel(axes_), 2, i); hold(ax, 'on');
    t = lyme_pick(W, strcmp(W.axis, axes_{i}));
    [x, o] = sort(t.sigma);
    series = {'cv_rmse', 'nested_rmse', 'validation_rmse_one_origin'};
    labs = {'CV, 66 months (settings chosen on these)', 'nested, 54 months (window fixed)', ...
            'validation, one origin, 42 months'};
    cols = {C.acc, C.acc2, C.acc4}; mk = {'o', 's', '^'};
    h = zeros(1, 3);
    for s = 1:3
        v = t.(series{s}); v = v(o);
        h(s) = plot(x, v, ['-' mk{s}], 'Color', cols{s}, 'MarkerFaceColor', cols{s}, 'LineWidth', 1.8, 'MarkerSize', 6);
    end
    gate = truthy(t.gate_passes); gate = gate(o);
    cvv = t.cv_rmse(o);
    if any(~gate)
        plot(x(~gate), cvv(~gate), 'x', 'Color', [0.7 0 0], 'MarkerSize', 12, 'LineWidth', 2);
    end
    ref = truthy(t.reference); sel = truthy(t.selected);
    yl = get(ax, 'YLim');
    yl(2) = yl(1) + 1.3*(yl(2) - yl(1));                     % headroom for the legend and the labels
    pad = 0.04*(max(x) - min(x));
    set(ax, 'XLim', [min(x) - pad, max(x) + pad]);           % the reference line off the frame
    for k = find(ref(:)')
        plot([t.sigma(k) t.sigma(k)], yl, '--', 'Color', C.grey, 'LineWidth', 1);
        if sel(k), lab = 'selected'; else, lab = 'best on this axis'; end
        text(t.sigma(k), yl(2), [lab ' '], 'Rotation', 90, 'HorizontalAlignment', 'right', ...
             'VerticalAlignment', 'bottom', 'FontSize', 7, 'Color', [0.35 0.35 0.35]);
    end
    set(ax, 'YLim', yl, 'XTick', x);
    if strcmp(axes_{i}, 'calendar')
        xlabel('memory window sigma (months)');
    else
        reach = t.reach_months_median(o);
        xlabel(sprintf('memory window sigma (years of warmth); reaches back about %s months', ...
                       strjoin(arrayfun(@(m) sprintf('%.0f', m), reach(:)', 'UniformOutput', false), ', ')));
    end
    ylabel('RMSE (cases per month)');
    title(sprintf('(%s) %s lags: error against the memory window', letter(li), axes_{i})); li = li + 1;
    if i == numel(axes_), legend(h, labs, 'Location', 'northwest', 'FontSize', 7); end
    grid on; box on;
end
nd = numel(drivers);
for i = 1:numel(axes_)
    kk = lyme_pick(K, strcmp(K.axis, axes_{i}));
    sig = unique(kk.sigma);
    cmap = window_colours(numel(sig));
    for j = 1:nd
        ax = subplot(1 + numel(axes_), nd, i*nd + j); hold(ax, 'on');
        hs = []; ls_ = {};
        longw = kk.weight(strcmp(kk.driver, drivers{j}) & kk.sigma >= median(sig) & truthy(kk.kept));
        for s = 1:numel(sig)
            m = strcmp(kk.driver, drivers{j}) & kk.sigma == sig(s);
            if ~any(m), continue; end
            removed = ~any(truthy(kk.kept(m)));
            sty = '-'; if removed, sty = ':'; end
            lw = 1.4; if s == numel(sig), lw = 2.4; end
            hs(end + 1) = plot(kk.lag(m), kk.weight(m), sty, 'Color', cmap(s, :), 'LineWidth', lw); %#ok<AGROW>
            ls_{end + 1} = sprintf('%g', sig(s)); %#ok<AGROW>
            if removed, ls_{end} = [ls_{end} ' (removed)']; end
        end
        if ~isempty(longw)
            lo = min([longw(:); 0]); hi = max([longw(:); 0]); pad = 0.6*max(hi - lo, 0.1);
            set(ax, 'YLim', [lo - pad, hi + pad]);
        end
        xl_ = get(ax, 'XLim'); plot(xl_, [0 0], '-', 'Color', [0.4 0.4 0.4], 'HandleVisibility', 'off');
        u = kk.unit{find(strcmp(kk.driver, drivers{j}), 1)};
        xlabel(sprintf('lag a (%s)', u)); ylabel('kernel weight');
        title(sprintf('(%s) K_%s, %s lags', letter(li), drivers{j}, axes_{i}), 'FontSize', 9); li = li + 1;
        if j == 1
            if strcmp(axes_{i}, 'calendar'), tl = 'window (months)'; else, tl = 'window (years)'; end
            legend(hs, ls_, 'Location', 'northeast', 'FontSize', 7);
            text(0.98, 0.03, [tl '; short windows may run off the axis'], 'Units', 'normalized', ...
                 'HorizontalAlignment', 'right', 'VerticalAlignment', 'bottom', 'FontSize', 7, 'Color', [0.4 0.4 0.4]);
        end
        grid on; box on;
    end
end
lyme_suptitle(f, sprintf(['Memory window of %s: how far back the kernels reach ' ...
                          '(dotted: kernel removed by the sparsity step)'], strjoin(drivers, '+')));
lyme_save(f, opt.outdir, 'ddsindy_memory_window', opt.dpi);
close(f);

% ---- the forecasts of every window -------------------------------------------------------------------------------
f = figure('Visible', opt.visible, 'Position', [40 40 1600 450*numel(axes_)]);
kinds = {'nested', 'validation one origin'};
li = 1;
for i = 1:numel(axes_)
    t = lyme_pick(W, strcmp(W.axis, axes_{i}));
    sig = sort(t.sigma);
    cmap = window_colours(numel(sig));
    if strcmp(axes_{i}, 'calendar'), u = 'mo'; else, u = 'yr'; end
    for j = 1:2
        ax = subplot(numel(axes_), 2, (i - 1)*2 + j); hold(ax, 'on');
        g0 = lyme_pick(F, strcmp(F.axis, axes_{i}) & strcmp(F.kind, kinds{j}));
        if isempty(g0.dn), continue; end
        v = obs.dn >= min(g0.dn) - 31 & obs.dn <= max(g0.dn);
        hs = plot(obs.dn(v), obs.cases(v), '.-', 'Color', C.ink, 'LineWidth', 1, 'MarkerSize', 12);
        ls_ = {'observed'};
        if j == 1, col = 'nested_rmse'; else, col = 'validation_rmse_one_origin'; end
        for s = 1:numel(sig)
            m = g0.sigma == sig(s);
            r = t.(col)(t.sigma == sig(s));
            lw = 1.3; if any(truthy(t.reference(t.sigma == sig(s)))), lw = 2.4; end
            hs(end + 1) = lyme_segments(g0.dn(m), g0.mu(m), '-', 'Color', cmap(s, :), 'LineWidth', lw); %#ok<AGROW>
            ls_{end + 1} = sprintf('%g %s (RMSE %.1f)', sig(s), u, r(1)); %#ok<AGROW>
        end
        set(ax, 'YLim', [0 1.3*max(g0.y)]);
        if j == 2
            yl_ = get(ax, 'YLim');
            plot([I.first_validation I.first_validation] - 15, yl_, ':', 'Color', C.ink, 'HandleVisibility', 'off');
        end
        datetick(ax, 'x', 'yyyy-mm', 'keeplimits');
        ylabel('monthly cases');
        if j == 1
            tt = 'nested forecasts (window fixed, other settings re-chosen in each outer fold)';
            loc = 'northwest';
        else
            tt = 'validation, one forecast from the end of training';
            loc = 'northeast';
        end
        title(sprintf('(%s) %s lags: %s', letter(li), axes_{i}, tt), 'FontSize', 9); li = li + 1;
        legend(hs, ls_, 'Location', loc, 'FontSize', 7);
        grid on; box on;
    end
end
lyme_suptitle(f, 'Forecasts with each memory window (thick line: the window chosen on this axis)');
lyme_save(f, opt.outdir, 'ddsindy_memory_window_forecasts', opt.dpi);
close(f);
end

function c = window_colours(n)
% light green (short window) -> teal -> dark purple (long window)
anchors = [0.62 0.85 0.30; 0.13 0.57 0.55; 0.27 0.00 0.33];
if n == 1, c = anchors(3, :); return; end
p = linspace(0, 1, n)';
c = zeros(n, 3);
for k = 1:3
    c(:, k) = interp1([0 0.5 1], anchors(:, k), p);
end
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
