function R = plot_comparison_train_valid(varargin)
%PLOT_COMPARISON_TRAIN_VALID  DD-SINDy against the DLM and the simple forecasts, on the same months.
%
%   R = plot_comparison_train_valid()
%   R = plot_comparison_train_valid('dd_model', 'c+A/cal')      % another DD-SINDy candidate (post hoc)
%
% Figures (in <folder>/matlab_figures):
%   comparison_train_valid_record   Jan 2009 - May 2026: (a) fit on all training months + one forecast
%                                    from the end of training; (b) rolling-origin forecasts
%   comparison_validation_zoom      the validation months: DD-SINDy, the DLM, SARIMAX and the baselines
%   comparison_validation_rmse      validation RMSE grouped by forecast protocol
%   comparison_nested_h2h           the nested months: DD-SINDy's nested procedure against the DLM;
%                                    the two months whose squared errors differ most are labelled
%   comparison_error_by_month       RMSE by calendar month: training fit, validation (one origin)
% and comparison_metrics.csv.  Reads results/figure_data/ only: nothing is refitted.
opt = lyme_options(struct('folder', '', 'dd_model', 'selected', 'outdir', '', 'visible', 'off', 'dpi', 200), varargin);
C = lyme_style();
T = lyme_read(opt.folder, 'ddsindy_trajectories');
D = lyme_read(opt.folder, 'dlnm_trajectories');
obs = lyme_read(opt.folder, 'observed');
I = lyme_info(opt.folder);
ex = strrep(I.dlnm_exposure, '_', ' ');
K = lyme_read(opt.folder, 'ddsindy_candidates');
sel = K.model{K.selected == 1};
if strcmpi(opt.dd_model, 'selected')
    ddm = sel;
else
    j = find(strcmp(K.code, opt.dd_model) | strcmp(K.model, opt.dd_model), 1);
    if isempty(j), error('lyme:model', 'no DD-SINDy candidate %s', opt.dd_model); end
    ddm = K.model{j};
end
code = K.code{strcmp(K.model, ddm)};
tag = ''; if ~strcmp(ddm, sel), tag = ' [shown for comparison, not selected]'; end
dd = @(kind) lyme_pick(T, strcmp(T.model, ddm) & strcmp(T.kind, kind));
m0 = @(kind) lyme_pick(T, strncmp(T.model, 'M0', 2) & strcmp(T.kind, kind));
dl = @(name, kind) lyme_pick(D, strcmp(D.model, name) & strcmp(D.kind, kind));
cap = 1.15*max(obs.cases);
R = struct('forecast', {}, 'protocol', {}, 'months', {}, 'n', {}, 'RMSE', {});

% ---- (1) the record --------------------------------------------------------------------------------------
f = figure('Visible', opt.visible, 'Position', [50 50 1500 1050]);
ax = subplot(2, 1, 1);
lyme_record_axes(ax, obs, I, 'ymax', cap, 'history_note', sprintf('history only for DD-SINDy:\nits memory window reads\nearlier counts'));
a = dd('fit'); b = dd('val_one'); c = dl('DLM', 'fit'); e = dl('DLM', 'val_one'); s = dl('SARIMAX', 'val_one');
hs = []; labs = {};
hs(end + 1) = plot(a.dn, a.mu, '-', 'Color', C.acc2, 'LineWidth', 1.8);
labs{end + 1} = sprintf('DD-SINDy %s: fit on all training months (RMSE %.1f, %d mo)', code, lyme_rmse(a.y, a.mu), numel(a.mu));
hs(end + 1) = plot(b.dn, b.mu, '--', 'Color', C.acc2, 'LineWidth', 2.5);
labs{end + 1} = sprintf('DD-SINDy %s: one forecast from %s (RMSE %.1f)', code, datestr(I.last_training, 'mmm yyyy'), lyme_rmse(b.y, b.mu));
hs(end + 1) = plot(c.dn, c.mu, '-', 'Color', C.acc, 'LineWidth', 1.8);
labs{end + 1} = sprintf('DLM %s: fit on all training months (RMSE %.1f)', ex, lyme_rmse(c.y, c.mu));
hs(end + 1) = plot(e.dn, e.mu, '--', 'Color', C.acc, 'LineWidth', 2.5);
labs{end + 1} = sprintf('DLM %s: one forecast from %s (RMSE %.1f)', ex, datestr(I.last_training, 'mmm yyyy'), lyme_rmse(e.y, e.mu));
if ~isempty(s.mu)
    hs(end + 1) = plot(s.dn, s.mu, '--', 'Color', C.acc4, 'LineWidth', 1.8);
    labs{end + 1} = sprintf('SARIMAX: one forecast (RMSE %.1f)', lyme_rmse(s.y, s.mu));
end
legend(hs, labs, 'Location', 'northwest', 'FontSize', 7.5, 'Interpreter', 'none');
title(sprintf(['DD-SINDy %s%s vs DLM, %s - %s\n(a) fitted on all training months, then ONE forecast from %s for ' ...
               'every validation month (same rule for both)'], ddm, tag, datestr(min(obs.dn), 'mmm yyyy'), ...
               datestr(max(obs.dn), 'mmm yyyy'), datestr(I.last_training, 'mmm yyyy')), 'Interpreter', 'none', 'FontSize', 10);
ax = subplot(2, 1, 2);
lyme_record_axes(ax, obs, I, 'ymax', cap, 'history_note', sprintf(['no forecasts before %s:\nthe first origin needs ' ...
                 'enough fitted months'], datestr(I.first_cv_month, 'mmm yyyy')));
a = dd('cv'); b = dd('val_rolling'); c = dl('DLM', 'cv'); s = dl('SARIMAX', 'cv');
hs = []; labs = {};
hs(end + 1) = lyme_segments(a.dn, a.mu, '-', 'Color', C.acc2, 'LineWidth', 1.6);
labs{end + 1} = sprintf('DD-SINDy %s: rolling-origin CV forecasts (RMSE %.1f, %d mo)', code, lyme_rmse(a.y, a.mu), numel(a.mu));
hs(end + 1) = plot(b.dn, b.mu, '-', 'Color', C.acc2, 'LineWidth', 3);
labs{end + 1} = sprintf('DD-SINDy %s: validation, rolling 6-month origins (RMSE %.1f)', code, lyme_rmse(b.y, b.mu));
hs(end + 1) = lyme_segments(c.dn, c.mu, '-', 'Color', C.acc, 'LineWidth', 1.6);
labs{end + 1} = sprintf('DLM: rolling-origin CV forecasts (RMSE %.1f, %d mo)', lyme_rmse(c.y, c.mu), numel(c.mu));
if ~isempty(s.mu)
    hs(end + 1) = lyme_segments(s.dn, s.mu, '-', 'Color', C.acc4, 'LineWidth', 1.2);
    labs{end + 1} = sprintf('SARIMAX: rolling-origin CV forecasts (RMSE %.1f)', lyme_rmse(s.y, s.mu));
end
hs(end + 1) = plot(e.dn, e.mu, '-', 'Color', C.acc, 'LineWidth', 3);
labs{end + 1} = sprintf('DLM: validation (no case-count input, so any origin gives this; RMSE %.1f)', lyme_rmse(e.y, e.mu));
legend(hs, labs, 'Location', 'northwest', 'FontSize', 7.5, 'Interpreter', 'none');
title('(b) rolling-origin forecasts: every month predicted by a model fitted only on earlier months', 'FontSize', 10);
lyme_save(f, opt.outdir, 'comparison_train_valid_record', opt.dpi);
close(f);

% ---- (2) the validation months ------------------------------------------------------------------------------
f = figure('Visible', opt.visible, 'Position', [50 50 1400 640]);
ax = axes('Parent', f); hold(ax, 'on');
v = obs.dn >= I.first_validation;
hs = plot(obs.dn(v), obs.cases(v), '.-', 'Color', C.ink, 'LineWidth', 1.4, 'MarkerSize', 12); labs = {'observed'};
items = {dd('val_rolling'), sprintf('DD-SINDy %s, rolling 6-month origins', code), '-', C.acc2, 3; ...
         dd('val_one'), sprintf('DD-SINDy %s, one 42-month run', code), '--', C.acc2, 2.5; ...
         dl('DLM', 'val_one'), sprintf('DLM %s, one origin', ex), '-', C.acc, 2.5; ...
         dl('SARIMAX', 'val_one'), 'SARIMAX + exposure, one origin', '-', C.acc4, 1.8; ...
         m0('val_one'), 'NB-GLM M0, no memory', '--', [0.4 0.4 0.4], 1.8; ...
         dl('seasonal naive', 'val_updated'), 'seasonal naive, same month last year', ':', [0.25 0.25 0.25], 2};
for k = 1:size(items, 1)
    t = items{k, 1};
    if isempty(t.mu), continue; end
    hs(end + 1) = plot(t.dn, t.mu, items{k, 3}, 'Color', items{k, 4}, 'LineWidth', items{k, 5}); %#ok<AGROW>
    labs{end + 1} = sprintf('%s (RMSE %.1f)', items{k, 2}, lyme_rmse(t.y, t.mu)); %#ok<AGROW>
end
xlim([I.first_validation - 20, max(obs.dn) + 20]);
set(ax, 'XTick', datenum(2023:2026, 1, 1)); datetick(ax, 'x', 'yyyy', 'keepticks', 'keeplimits');
legend(hs, labs, 'Location', 'northwest', 'FontSize', 8, 'Interpreter', 'none');
ylabel('monthly cases'); grid on; box on;
title(sprintf('Validation, %s - %s (%d months; retrospective, not blind; weather known)', datestr(I.first_validation, 'mmm yyyy'), ...
              datestr(max(obs.dn), 'mmm yyyy'), I.validation_months));
lyme_save(f, opt.outdir, 'comparison_validation_zoom', opt.dpi);
close(f);

% ---- (3) validation RMSE by protocol ---------------------------------------------------------------------------
upd = {sprintf('DD-SINDy %s, rolling 6-month origins', code), dd('val_rolling'), C.acc2; ...
       'seasonal naive (updated monthly)', dl('seasonal naive', 'val_updated'), C.grey};
one = {'SARIMAX + exposure', dl('SARIMAX', 'val_one'), C.acc; ...
       sprintf('DD-SINDy %s, one 42-month run', code), dd('val_one'), C.acc2; ...
       'seasonal naive (recursive)', dl('seasonal naive (recursive)', 'val_one'), C.grey; ...
       'NB-GLM M0, no memory', m0('val_one'), C.grey; ...
       sprintf('DLM %s', ex), dl('DLM', 'val_one'), C.acc};
names = {}; vals = []; cols = [];
for blk = {upd, one}
    B = blk{1};
    r = cellfun(@(t) lyme_rmse(t.y, t.mu), B(:, 2));
    keep = isfinite(r);
    B = B(keep, :); r = r(keep);
    [r, o] = sort(r); B = B(o, :);
    names = [names; B(:, 1)]; vals = [vals; r]; cols = [cols; cell2mat(B(:, 3))]; %#ok<AGROW>
end
nu = sum(isfinite(cellfun(@(t) lyme_rmse(t.y, t.mu), upd(:, 2))));
f = figure('Visible', opt.visible, 'Position', [50 50 1200 520]);
ax = axes('Parent', f); hold(ax, 'on');
y = numel(vals):-1:1;
for k = 1:numel(vals)
    fill([0 vals(k) vals(k) 0], y(k) + [-0.35 -0.35 0.35 0.35], cols(k, :), 'EdgeColor', 'none', 'Parent', ax);
    text(vals(k), y(k), sprintf('  %.1f', vals(k)), 'VerticalAlignment', 'middle', 'FontSize', 9);
    R(end + 1) = struct('forecast', names{k}, 'protocol', ifelse(k <= nu, 'updated', 'one origin'), ...
                        'months', 'validation', 'n', I.validation_months, 'RMSE', vals(k)); %#ok<AGROW>
end
plot(ax, [0 1.3*max(vals)], [numel(vals) - nu + 0.5, numel(vals) - nu + 0.5], 'k--');
text(1.28*max(vals), numel(vals) - nu + 0.75, 'updated with observed counts', 'HorizontalAlignment', 'right', 'FontSize', 9);
text(1.28*max(vals), numel(vals) - nu + 0.25, sprintf('one origin (%s)', datestr(I.last_training, 'mmm yyyy')), ...
     'HorizontalAlignment', 'right', 'FontSize', 9);
set(ax, 'YTick', fliplr(y), 'YTickLabel', flipud(names(:)), 'XLim', [0 1.3*max(vals)], 'YLim', [0.4 numel(vals) + 0.6]);
xlabel(sprintf('RMSE (cases), %s - %s (%d months)', datestr(I.first_validation, 'mmm yyyy'), datestr(max(obs.dn), 'mmm yyyy'), I.validation_months));
title('Validation RMSE by forecast protocol (orange DD-SINDy, blue DLM side, grey baselines)');
grid on; box on;
lyme_save(f, opt.outdir, 'comparison_validation_rmse', opt.dpi);
close(f);

% ---- (4) the nested months -----------------------------------------------------------------------------------------
N = lyme_read(opt.folder, 'ddsindy_nested');
c = dl('DLM', 'cv');
[ok, loc] = ismember(N.dn, c.dn);
dln = nan(size(N.dn)); dln(ok) = c.mu(loc(ok));
f = figure('Visible', opt.visible, 'Position', [50 50 1400 560]);
ax = axes('Parent', f); hold(ax, 'on');
hs = plot(N.dn, N.observed, '.-', 'Color', C.ink, 'LineWidth', 1.2, 'MarkerSize', 12);
hs(2) = plot(N.dn, N.ddsindy, '-', 'Color', C.acc2, 'LineWidth', 2.2);
hs(3) = plot(N.dn, dln, '-', 'Color', C.acc, 'LineWidth', 2.2);
closer = sum(abs(dln - N.observed) < abs(N.ddsindy - N.observed));
d2 = abs((N.ddsindy - N.observed).^2 - (dln - N.observed).^2);
[~, o] = sort(d2, 'descend');
for k = o(1:min(2, end))'
    yk = max([N.observed(k), N.ddsindy(k), dln(k)]);
    text(N.dn(k), yk*1.08 + 10, sprintf('%s\n|error| DD-SINDy %.0f, DLM %.0f', datestr(N.dn(k), 'mmm yyyy'), ...
         abs(N.ddsindy(k) - N.observed(k)), abs(dln(k) - N.observed(k))), 'HorizontalAlignment', 'center', 'FontSize', 8);
end
legend(hs, {'observed', sprintf('DD-SINDy nested procedure (RMSE %.1f)', lyme_rmse(N.observed, N.ddsindy)), ...
            sprintf('DLM (CV forecasts: it chooses nothing; RMSE %.1f)', lyme_rmse(N.observed, dln))}, 'Location', 'northwest');
ylim([0 1.25*max([N.observed; N.ddsindy; dln])]);
xlim([min(N.dn) - 20, max(N.dn) + 20]);
[yy, mm] = meshgrid(2018:2022, [1 7]);
set(ax, 'XTick', datenum(yy(:), mm(:), 1)); datetick(ax, 'x', 'mmm yyyy', 'keepticks', 'keeplimits');
ylabel('monthly cases'); grid on; box on;
title(sprintf('Nested forecasts on the %d shared months (%s - %s); DLM closer in %d', numel(N.dn), ...
              datestr(min(N.dn), 'mmm yyyy'), datestr(max(N.dn), 'mmm yyyy'), closer));
lyme_save(f, opt.outdir, 'comparison_nested_h2h', opt.dpi);
close(f);
R(end + 1) = struct('forecast', 'DD-SINDy nested', 'protocol', 'nested', 'months', 'nested', 'n', numel(N.dn), ...
                    'RMSE', lyme_rmse(N.observed, N.ddsindy));
R(end + 1) = struct('forecast', 'DLM', 'protocol', 'CV (no choice to nest)', 'months', 'nested', 'n', numel(N.dn), ...
                    'RMSE', lyme_rmse(N.observed, dln));

% ---- (5) error by calendar month -------------------------------------------------------------------------------------
a = dd('fit'); c = dl('DLM', 'fit');                     % the months both fit
[ok, loc] = ismember(a.dn, c.dn);
a = lyme_pick(a, ok); c = lyme_pick(c, loc(ok));
b = dd('val_one'); e = dl('DLM', 'val_one');
f = figure('Visible', opt.visible, 'Position', [50 50 1400 580]);
parts = {a, c, sprintf('Training: fit on all training months, %s - %s (%d months)', datestr(min(a.dn), 'mmm yyyy'), ...
                      datestr(max(a.dn), 'mmm yyyy'), numel(a.dn)); ...
         b, e, sprintf('Validation, both forecast from %s, %s - %s (%d months)', datestr(I.last_training, 'mmm yyyy'), ...
                      datestr(min(b.dn), 'mmm yyyy'), datestr(max(b.dn), 'mmm yyyy'), numel(b.dn))};
for p = 1:2
    ax = subplot(1, 2, p);
    x = parts{p, 1}; z = parts{p, 2};
    mx = month_of(x.dn); mz = month_of(z.dn);
    r = zeros(12, 2);
    for m = 1:12
        r(m, 1) = lyme_rmse(z.y(mz == m), z.mu(mz == m));
        r(m, 2) = lyme_rmse(x.y(mx == m), x.mu(mx == m));
    end
    bb = bar(ax, r, 'grouped');
    set(bb(1), 'FaceColor', C.acc); set(bb(2), 'FaceColor', C.acc2);
    set(ax, 'XTick', 1:12, 'XTickLabel', {'J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'}, 'XLim', [0.4 12.6]);
    ylabel('RMSE (cases)'); grid on; box on;
    title(sprintf('%s\nblue: DLM %s;  orange: DD-SINDy %s', parts{p, 3}, ex, code), 'FontSize', 8.5, 'Interpreter', 'none');
end
lyme_save(f, opt.outdir, 'comparison_error_by_month', opt.dpi);
close(f);

fid = fopen(fullfile(opt.outdir, 'comparison_metrics.csv'), 'w');
fprintf(fid, 'forecast,protocol,months,n,RMSE\n');
for k = 1:numel(R)
    fprintf(fid, '"%s",%s,%s,%d,%.4f\n', R(k).forecast, R(k).protocol, R(k).months, R(k).n, R(k).RMSE);
end
fclose(fid);
end

function m = month_of(dn)
v = datevec(dn);
m = v(:, 2);
end

function v = ifelse(c, a, b)
if c, v = a; else, v = b; end
end
