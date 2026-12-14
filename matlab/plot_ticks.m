function P = plot_ticks(varargin)
%PLOT_TICKS  The tick model and the tick parameters estimated through DD-SINDy.
%
%   P = plot_ticks()
%
% Figures (in <folder>/matlab_figures):
%   ticks_simulated         the Wu et al. (2013) model driven by the Ontario temperatures (published
%                           parameters): nymph and adult densities, infection, mice, and the share
%                           of the active infected ticks by calendar month
%   ticks_calibration       the four parameters calibrated through DD-SINDy (estimate vs published in
%                           its search range), the particle-swarm history, the tick season under the
%                           published vs calibrated parameters, and the model's forecasts with each
%   ticks_identifiability   which tick-model parameters monthly cases can inform through the model
%                           (local Fisher information, one parameter at a time)
% Reads results/figure_data/ (ticks_monthly, tick_calibration, tick_calibration_history,
% tick_calibration_forecasts, tick_identifiability).  The estimates are reported only: the
% analysis keeps the published parameters.
opt = lyme_options(struct('folder', '', 'outdir', '', 'visible', 'off', 'dpi', 200), varargin);
C = lyme_style();
obs = lyme_read(opt.folder, 'observed');
I = lyme_info(opt.folder);
M = lyme_read(opt.folder, 'ticks_monthly');
pub = lyme_pick(M, strcmp(M.params, 'published') & M.dn <= max(obs.dn) + 92);
mon = @(t) month_of(t.dn);

% ---- the simulated ticks ----------------------------------------------------------------------------------
f = figure('Visible', opt.visible, 'Position', [50 50 1500 850]);
subplot(2, 3, 1); hold on;
plot(pub.dn, pub.questing_nymphs, 'Color', C.acc, 'LineWidth', 1.3);
plot(pub.dn, pub.infected_nymphs, 'Color', C.acc2, 'LineWidth', 1.3);
legend({'questing nymphs', 'infected questing nymphs'}, 'Location', 'northwest', 'FontSize', 8);
title('Nymphs (arbitrary units)'); xl(pub); grid on; box on;
subplot(2, 3, 2); hold on;
plot(pub.dn, pub.nymph_infection, 'Color', C.acc2, 'LineWidth', 1.3);
plot(pub.dn, pub.adult_infection, 'Color', C.acc4, 'LineWidth', 1.3);
legend({'nymphs', 'adults'}, 'Location', 'southeast', 'FontSize', 8);
title('Infection prevalence'); xl(pub); grid on; box on;
subplot(2, 3, 3);
plot(pub.dn, pub.infected_mice, 'Color', C.acc3, 'LineWidth', 1.3);
title('Infected fraction of mice'); xl(pub); grid on; box on;
subplot(2, 3, 4); hold on;
plot(pub.dn, pub.questing_adults, 'Color', C.acc, 'LineWidth', 1.3);
plot(pub.dn, pub.infected_adults, 'Color', C.acc4, 'LineWidth', 1.3);
legend({'questing adults', 'infected questing adults'}, 'Location', 'northwest', 'FontSize', 8);
title('Adults (arbitrary units)'); xl(pub); grid on; box on;
cols = {'active_infected_nymphs', 'active_infected_adults'}; labs = {'nymphs (Nq)', 'adults (Na)'};
colr = {C.acc2, C.acc4};
for k = 1:2
    subplot(2, 3, 4 + k);
    s = share_by_month(mon(pub), pub.(cols{k}));
    bar(1:12, s, 'FaceColor', colr{k}, 'EdgeColor', 'none');
    set(gca, 'XTick', 1:12); xlabel('calendar month'); grid on; box on;
    title(sprintf('Active infected %s by month', labs{k}));
end
lyme_suptitle(f, 'Wu et al. (2013) tick model driven by the Ontario temperature record (published parameters)');
lyme_save(f, opt.outdir, 'ticks_simulated', opt.dpi);
close(f);

% ---- the calibration through DD-SINDy -------------------------------------------------------------------
P = struct();
if ~exist(fullfile(opt.folder, 'figure_data', 'tick_calibration.csv'), 'file'), return; end
tc = lyme_read(opt.folder, 'tick_calibration');
fc = lyme_read(opt.folder, 'tick_calibration_forecasts');
model = fc.model{1};
P.parameters = tc;
f = figure('Visible', opt.visible, 'Position', [50 50 1500 950]);
ax = subplot(2, 2, 1); hold(ax, 'on');
n = numel(tc.parameter);
names = struct('m7', 'm7  questing-nymph mortality (/day)', 'D3_a', 'D3_a  larva -> nymph development, coefficient', ...
               'D3_b', 'D3_b  larva -> nymph development, exponent', 'diapause_doy', 'diapause day of year', ...
               'D4_a', 'D4_a  nymph -> adult development, coefficient', 'D4_b', 'D4_b  nymph -> adult development, exponent');
if isfield(tc, 'meaning')                                    % the meaning of every parameter is in the file
    for k = 1:n, names.(tc.parameter{k}) = [tc.parameter{k} '  ' tc.meaning{k}]; end
end
yl = {};
for k = 1:n
    y = n - k + 1;
    plot([0 1], [y y], '-', 'Color', [0.8 0.8 0.8], 'LineWidth', 8);
    plot(tc.u_published(k), y, 'd', 'Color', C.grey, 'MarkerFaceColor', C.grey, 'MarkerSize', 10);
    mec = C.acc2; if strcmpi(char(string_of(tc.at_bound(k))), 'true'), mec = [0.7 0 0]; end
    plot(tc.u_estimate(k), y, 'o', 'Color', mec, 'MarkerFaceColor', C.acc2, 'MarkerSize', 10, 'LineWidth', 2);
    fmt = '%.4g'; if strcmp(tc.parameter{k}, 'diapause_doy'), fmt = '%.0f'; end
    text(0, y + 0.3, sprintf(fmt, tc.lower(k)), 'FontSize', 7, 'Color', [0.45 0.45 0.45]);
    text(1, y + 0.3, sprintf(fmt, tc.upper(k)), 'FontSize', 7, 'Color', [0.45 0.45 0.45], 'HorizontalAlignment', 'right');
    lab = sprintf(fmt, tc.estimate(k));
    if strcmpi(char(string_of(tc.at_bound(k))), 'true'), lab = [lab '  (on a bound)']; end
    text(tc.u_estimate(k), y - 0.32, lab, 'FontSize', 8, 'Color', C.acc2, 'HorizontalAlignment', 'center');
    if isfield(names, tc.parameter{k}), yl{y} = names.(tc.parameter{k}); else, yl{y} = tc.parameter{k}; end %#ok<AGROW>
end
set(ax, 'YTick', 1:n, 'YTickLabel', yl, 'XLim', [-0.05 1.05], 'YLim', [0.3 n + 0.6], 'FontSize', 8);
xlabel('position in the search range (log scale for rates)');
h1 = plot(nan, nan, 'd', 'Color', C.grey, 'MarkerFaceColor', C.grey); h2 = plot(nan, nan, 'o', 'Color', C.acc2, 'MarkerFaceColor', C.acc2);
legend([h1 h2], {'published', 'estimate through DD-SINDy'}, 'Location', 'southeast', 'FontSize', 8);
title(sprintf('(a) %d tick parameter(s), calibrated through %s', n, model), 'Interpreter', 'none');
grid on; box on;
ax = subplot(2, 2, 2); hold(ax, 'on');
cvp = lyme_pick(fc, strcmp(fc.params, 'published') & strcmp(fc.kind, 'cv'));
r0 = lyme_rmse(cvp.y, cvp.mu);
hs = []; labs = {};
if exist(fullfile(opt.folder, 'figure_data', 'tick_calibration_history.csv'), 'file')
    H = lyme_read(opt.folder, 'tick_calibration_history');
    hs(end + 1) = plot(H.iteration, H.best_cv_rmse, 'o-', 'Color', C.acc2, 'LineWidth', 1.5); labs{end + 1} = 'best CV RMSE of the swarm';
    P.history = H;
    xlim([min(H.iteration) - 0.5, max(H.iteration) + 0.5]);
end
hs(end + 1) = plot(get(ax, 'XLim'), [r0 r0], '--', 'Color', C.grey, 'LineWidth', 1.5);
labs{end + 1} = sprintf('published parameters (%.2f)', r0);
legend(hs, labs, 'Location', 'northeast', 'FontSize', 8);
xlabel('swarm iteration'); ylabel('CV RMSE (cases)'); grid on; box on;
title(sprintf(['(b) Particle swarm on the CV RMSE (the same folds chose the model:\n' ...
               'an optimised development score, not an accuracy estimate)']), 'FontSize', 9);
ax = subplot(2, 2, 3); hold(ax, 'on');
hs = []; labs = {};
st = {'-', '--'}; pr = {'published', 'calibrated'};
for p = 1:2
    t = lyme_pick(M, strcmp(M.params, pr{p}) & M.dn <= I.last_training);
    if isempty(t.dn), continue; end
    hs(end + 1) = plot(1:12, share_by_month(mon(t), t.active_infected_nymphs), [st{p} 'o'], 'Color', C.acc2, 'LineWidth', 2, 'MarkerSize', 4); %#ok<AGROW>
    labs{end + 1} = ['nymphs, ' pr{p}]; %#ok<AGROW>
    hs(end + 1) = plot(1:12, share_by_month(mon(t), t.active_infected_adults), [st{p} 'o'], 'Color', C.acc4, 'LineWidth', 2, 'MarkerSize', 4); %#ok<AGROW>
    labs{end + 1} = ['adults, ' pr{p}]; %#ok<AGROW>
end
legend(hs, labs, 'Location', 'northeast', 'FontSize', 8);
set(ax, 'XTick', 1:12); xlabel('calendar month'); ylabel('share of the year''s activity'); grid on; box on;
title('(c) The tick season the drivers carry: published vs calibrated parameters');
ax = subplot(2, 2, 4); hold(ax, 'on');
v = obs.dn >= datenum(2016, 7, 1);
hs = plot(obs.dn(v), obs.cases(v), '.-', 'Color', C.ink, 'LineWidth', 1, 'MarkerSize', 10); labs = {'observed'};
colr = {C.grey, C.acc2};
for p = 1:2
    for kind = {'cv', 'val_one'}
        t = lyme_pick(fc, strcmp(fc.params, pr{p}) & strcmp(fc.kind, kind{1}));
        ls = '-'; nm = 'CV'; if strcmp(kind{1}, 'val_one'), ls = '--'; nm = 'validation one origin'; end
        hs(end + 1) = lyme_segments(t.dn, t.mu, ls, 'Color', colr{p}, 'LineWidth', 1.8); %#ok<AGROW>
        labs{end + 1} = sprintf('%s, %s (RMSE %.1f)', pr{p}, nm, lyme_rmse(t.y, t.mu)); %#ok<AGROW>
    end
end
yl_ = get(ax, 'YLim');
plot([I.first_validation I.first_validation] - 15, yl_, ':', 'Color', C.ink, 'HandleVisibility', 'off');
set(ax, 'XTick', datenum(2017:2026, 1, 1)); datetick(ax, 'x', 'yyyy', 'keepticks');
legend(hs, labs, 'Location', 'northwest', 'FontSize', 7.5);
ylabel('monthly cases'); grid on; box on;
title(sprintf('(d) %s with published vs calibrated tick parameters', model), 'Interpreter', 'none');
lyme_suptitle(f, 'Tick-model parameters estimated through DD-SINDy (reported only: the analysis keeps the published values)');
lyme_save(f, opt.outdir, 'ticks_calibration', opt.dpi);
close(f);

% ---- identifiability ----------------------------------------------------------------------------------------
if ~exist(fullfile(opt.folder, 'figure_data', 'tick_identifiability.csv'), 'file'), return; end
ti = lyme_read(opt.folder, 'tick_identifiability');
P.identifiability = ti;
hw = ti.half_width_natural_steps;
cap = 1e5;
noeff = ~isfinite(hw);
hw(noeff | hw > cap) = cap;
[hw, o] = sort(hw, 'descend');
par = ti.parameter(o); mean_ = ti.meaning(o); cal = ti.calibrated(o);
if iscell(cal), cal = strcmpi(cal, 'true'); end
f = figure('Visible', opt.visible, 'Position', [50 50 900 1150]);
ax = axes('Parent', f, 'Position', [0.42 0.08 0.53 0.84]); hold(ax, 'on');
n = numel(hw); y = 1:n;
fill([1e-2 1 1 1e-2], [0 0 n + 1 n + 1], [0.92 0.95 0.99], 'EdgeColor', 'none');
plot([1 1], [0 n + 1], '-', 'Color', [0.16 0.47 0.84]);
for k = 1:n, plot([1e-2 hw(k)], [k k], '-', 'Color', [0.89 0.89 0.87]); end
id = hw < 1;
plot(hw(~id), y(~id), 'o', 'MarkerFaceColor', [0.6 0.6 0.58], 'MarkerEdgeColor', 'none', 'MarkerSize', 5);
plot(hw(id), y(id), 'o', 'MarkerFaceColor', [0.16 0.47 0.84], 'MarkerEdgeColor', 'none', 'MarkerSize', 6);
plot(hw(cal), y(cal), 'o', 'MarkerEdgeColor', [0.92 0.41 0.2], 'MarkerFaceColor', 'none', 'MarkerSize', 11, 'LineWidth', 1.5);
set(ax, 'XScale', 'log', 'XLim', [1e-2 2e5], 'YLim', [0.2 n + 0.8], 'YTick', y, 'FontSize', 7);
set(ax, 'YTickLabel', strcat(par, {'  '}, mean_));
xlabel(sprintf(['95%% interval half-width, natural steps (log scale)\n1 step = factor 2 (rates, coefficients, ' ...
                'exponents); 10 days; 1 C']));
title(sprintf('Which tick-model parameters can monthly cases inform\nthrough %s?', ti.model{1}), 'Interpreter', 'none', 'FontSize', 9);
h1 = plot(nan, nan, 'o', 'MarkerFaceColor', [0.16 0.47 0.84], 'MarkerEdgeColor', 'none');
h2 = plot(nan, nan, 'o', 'MarkerFaceColor', [0.6 0.6 0.58], 'MarkerEdgeColor', 'none');
h3 = plot(nan, nan, 'o', 'MarkerEdgeColor', [0.92 0.41 0.2], 'MarkerFaceColor', 'none', 'LineWidth', 1.5);
legend([h1 h2 h3], {'identifiable alone (< 1 step)', 'not identifiable alone', 'calibrated through DD-SINDy'}, ...
       'Location', 'southeast', 'FontSize', 7);
grid on; box on;
lyme_save(f, opt.outdir, 'ticks_identifiability', opt.dpi);
close(f);
end

function xl(t)
xlim([min(t.dn) - 20, max(t.dn) + 20]);
set(gca, 'XTick', datenum(2010:4:2026, 1, 1)); datetick('x', 'yyyy', 'keepticks', 'keeplimits');
end

function m = month_of(dn)
v = datevec(dn);
m = v(:, 2);
end

function s = share_by_month(m, x)
s = zeros(1, 12);
for k = 1:12, s(k) = mean(x(m == k)); end
s = s/sum(s);
end

function s = string_of(v)
if iscell(v), s = v{1}; elseif ischar(v), s = v; elseif v, s = 'true'; else, s = 'false'; end
end
