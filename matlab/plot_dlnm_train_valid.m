function M = plot_dlnm_train_valid(varargin)
%PLOT_DLM_TRAIN_VALID  The complete record of the DLM and the comparators, Jan 2009 - May 2026.
%
%   M = plot_dlnm_train_valid()                                  % the pre-declared DLM
%   M = plot_dlnm_train_valid('models', 'all')                   % every model, one figure each
%   M = plot_dlnm_train_valid('models', {'DLM', 'SARIMAX'})
%
% Reads results/figure_data/ (dlnm_trajectories, observed, run_info) and draws for each model the
% observed counts, its fit on all training months (NB models), its rolling-origin CV forecasts and
% its validation forecast (one origin; the seasonal naive also updated monthly).  It also draws
% every model in small panels (dlnm_train_valid_all_models) and the validation overlay with the
% CV and validation RMSE of every model (dlnm_validation_overlay), and writes
% dlnm_model_metrics.csv.  "DLM, <exposure>" are the same DLM with another exposure (a
% sensitivity check: the analysis keeps the pre-declared exposure).  Nothing is refitted.
%
% Options: 'folder', 'models', 'outdir', 'visible', 'dpi', 'overview', 'overlay' (as in
%          plot_ddsindy_train_valid)
opt = lyme_options(struct('folder', '', 'models', 'DLM', 'outdir', '', 'visible', 'off', 'dpi', 200, ...
                          'overview', true, 'overlay', true), varargin);
C = lyme_style();
T = lyme_read(opt.folder, 'dlnm_trajectories');
obs = lyme_read(opt.folder, 'observed');
I = lyme_info(opt.folder);
pick = @(name, kind) lyme_pick(T, strcmp(T.model, name) & strcmp(T.kind, kind));
base = {'seasonal naive', 'seasonal naive (recursive)', 'M0 (season only)', 'SARIMAX', 'DLM'};
others = setdiff(unique(T.model), base);
names = [base(ismember(base, unique(T.model))), others(:)'];
cap = 1.3*max(obs.cases);
pal = [C.grey; 0.75 0.75 0.75; 0.36 0.60 0.80; C.acc4; C.acc; lines(numel(others))];

% ---- metrics -------------------------------------------------------------------------------------
M = struct('model', {}, 'fit_RMSE', {}, 'cv_RMSE', {}, 'cv_n', {}, 'val_RMSE', {}, 'val_protocol', {});
for k = 1:numel(names)
    [vt, vk] = validation_of(pick, names{k});
    ft = pick(names{k}, 'fit'); cv = pick(names{k}, 'cv');
    M(end + 1) = struct('model', names{k}, 'fit_RMSE', lyme_rmse(ft.y, ft.mu), 'cv_RMSE', lyme_rmse(cv.y, cv.mu), ...
                        'cv_n', numel(cv.mu), 'val_RMSE', lyme_rmse(vt.y, vt.mu), 'val_protocol', vk); %#ok<AGROW>
end
if ~exist(opt.outdir, 'dir'), mkdir(opt.outdir); end
fid = fopen(fullfile(opt.outdir, 'dlnm_model_metrics.csv'), 'w');
fprintf(fid, 'model,fit_RMSE,cv_RMSE,cv_months,validation_RMSE,validation_protocol\n');
for k = 1:numel(M)
    fprintf(fid, '"%s",%.4f,%.4f,%d,%.4f,%s\n', M(k).model, M(k).fit_RMSE, M(k).cv_RMSE, M(k).cv_n, M(k).val_RMSE, M(k).val_protocol);
end
fclose(fid);

% ---- one record per requested model ------------------------------------------------------------------
if ischar(opt.models) && strcmpi(opt.models, 'all'), want = names; else, want = cellstr(opt.models); end
for k = 1:numel(want)
    name = want{k};
    if ~any(strcmp(names, name)), warning('lyme:model', 'no model %s', name); continue; end
    f = figure('Visible', opt.visible, 'Position', [50 50 1400 540]);
    ax = axes('Parent', f);
    lyme_record_axes(ax, obs, I, 'ymax', cap, 'history_note', sprintf(['no rolling-origin forecast before %s:\n' ...
                     'each origin is fitted on earlier months only'], datestr(I.first_cv_month, 'mmm yyyy')));
    hs = []; labs = {};
    colr = pal(strcmp(names, name), :); if strcmp(name, 'DLM'), colr = C.acc; end
    ft = pick(name, 'fit'); cv = pick(name, 'cv'); [vt, vk] = validation_of(pick, name);
    if ~isempty(ft.mu)
        hs(end + 1) = plot(ft.dn, ft.mu, ':', 'Color', colr, 'LineWidth', 2); %#ok<AGROW>
        labs{end + 1} = sprintf('fit on all training months, %s - %s (in-sample), RMSE %.1f', datestr(ft.dn(1), 'mmm yyyy'), ...
                                datestr(ft.dn(end), 'mmm yyyy'), lyme_rmse(ft.y, ft.mu)); %#ok<AGROW>
    end
    if ~isempty(cv.mu)
        hs(end + 1) = lyme_segments(cv.dn, cv.mu, '-', 'Color', colr, 'LineWidth', 1.5); %#ok<AGROW>
        labs{end + 1} = sprintf('training period: rolling-origin CV forecasts (%d mo), RMSE %.1f', numel(cv.mu), lyme_rmse(cv.y, cv.mu)); %#ok<AGROW>
    end
    if ~isempty(vt.mu)
        hs(end + 1) = plot(vt.dn, vt.mu, '-', 'Color', colr, 'LineWidth', 3); %#ok<AGROW>
        labs{end + 1} = sprintf('validation: %s (%d mo), RMSE %.1f', vk, numel(vt.mu), lyme_rmse(vt.y, vt.mu)); %#ok<AGROW>
    end
    legend(hs, labs, 'Location', 'northwest', 'FontSize', 8, 'Interpreter', 'none');
    if strcmp(name, 'DLM')
        tag = sprintf('the pre-declared DLM (%s)', I.dlnm_exposure_label);
    elseif strncmp(name, 'DLM, ', 5)
        tag = 'another exposure: a sensitivity check (not the analysis)';
    else
        tag = 'comparator';
    end
    title(sprintf('%s  -  %s', name, tag), 'Interpreter', 'none');
    lyme_save(f, opt.outdir, ['dlnm_train_valid_' safe(name)], opt.dpi);
    close(f);
end

% ---- every model in small panels ---------------------------------------------------------------------
if opt.overview
    f = figure('Visible', opt.visible, 'Position', [50 50 1500 1150]);
    nr = ceil(numel(names)/2);
    for q = 1:numel(names)
        name = names{q};
        ax = subplot(nr, 2, q);
        lyme_record_axes(ax, obs, I, 'ymax', cap, 'labels', false);
        colr = pal(q, :);
        ft = pick(name, 'fit'); cv = pick(name, 'cv'); [vt, ~] = validation_of(pick, name);
        if ~isempty(ft.mu), plot(ft.dn, ft.mu, ':', 'Color', colr, 'LineWidth', 1.2); end
        if ~isempty(cv.mu), lyme_segments(cv.dn, cv.mu, '-', 'Color', colr, 'LineWidth', 1); end
        if ~isempty(vt.mu), plot(vt.dn, vt.mu, '-', 'Color', colr, 'LineWidth', 2.2); end
        s = '';
        if ~isempty(ft.mu), s = sprintf('fit %.1f, ', lyme_rmse(ft.y, ft.mu)); end
        if isfinite(M(q).cv_RMSE), s = sprintf('%sCV %.1f, ', s, M(q).cv_RMSE); end
        title(sprintf('%s%s\nRMSE: %svalidation %.1f', name, ifpre(name), s, M(q).val_RMSE), ...
              'Interpreter', 'none', 'FontSize', 8);
        set(ax, 'FontSize', 7); ylabel('');
    end
    annotation(f, 'textbox', [0.05 0.0 0.9 0.03], 'String', ['Dotted: fit on all training months (NB models); thin: ' ...
               'rolling-origin CV forecasts; thick: validation forecasts (one origin; the seasonal naive updated monthly). ' ...
               'Same y-axis in all panels.'], 'EdgeColor', 'none', 'FontSize', 8, 'HorizontalAlignment', 'center');
    lyme_save(f, opt.outdir, 'dlnm_train_valid_all_models', opt.dpi);
    close(f);
end

% ---- the validation overlay and CV vs validation RMSE ----------------------------------------------
if opt.overlay
    f = figure('Visible', opt.visible, 'Position', [50 50 1500 600]);
    ax = subplot(1, 2, 1); hold(ax, 'on');
    v = obs.dn >= I.first_validation;
    hs = plot(obs.dn(v), obs.cases(v), '.-', 'Color', C.ink, 'LineWidth', 1.6, 'MarkerSize', 12);
    labs = {'observed'};
    for k = 1:numel(names)
        [vt, ~] = validation_of(pick, names{k});
        lw = 1.2; if strcmp(names{k}, 'DLM'), lw = 3; end
        hs(end + 1) = plot(vt.dn, vt.mu, '-', 'Color', pal(k, :), 'LineWidth', lw); %#ok<AGROW>
        labs{end + 1} = sprintf('%s  (RMSE %.1f)', names{k}, M(k).val_RMSE); %#ok<AGROW>
    end
    xlim([I.first_validation - 20, max(obs.dn) + 20]);
    set(ax, 'XTick', datenum(2023:2026, 1, 1)); datetick(ax, 'x', 'yyyy', 'keepticks', 'keeplimits');
    legend(hs, labs, 'Location', 'northwest', 'FontSize', 7, 'Interpreter', 'none');
    title(sprintf('Retrospective validation, %s - %s: one origin (%s)', datestr(I.first_validation, 'mmm yyyy'), ...
                  datestr(max(obs.dn), 'mmm yyyy'), datestr(I.last_training, 'mmm yyyy')), 'FontSize', 9);
    ylabel('monthly cases'); grid on; box on;
    ax = subplot(1, 2, 2);
    r = [[M.cv_RMSE]' [M.val_RMSE]'];
    b = bar(ax, r, 'grouped');
    set(b(1), 'FaceColor', C.acc); set(b(2), 'FaceColor', [0.85 0.55 0.25]);
    set(ax, 'FontSize', 8, 'XLim', [0 numel(M) + 1], 'YLim', [0 1.1*max(r(:))]);
    short = regexprep(names, '^DLM, ', 'DLM ');
    lyme_rotated_labels(ax, 1:numel(M), short, 7);
    for k = 1:numel(M)
        text(k + 0.15, r(k, 2), sprintf('%.0f', r(k, 2)), 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', 7);
    end
    ylabel('RMSE (cases)');
    title(sprintf('CV vs validation RMSE by model\nblue: CV (%d mo); orange: validation (%d mo)', I.cv_months, I.validation_months), 'FontSize', 9);
    grid on; box on;
    pos = get(ax, 'Position'); set(ax, 'Position', [pos(1) pos(2) + 0.17 pos(3) pos(4) - 0.2]);
    lyme_save(f, opt.outdir, 'dlnm_validation_overlay', opt.dpi);
    close(f);
end
end

function [vt, vk] = validation_of(pick, name)
vt = pick(name, 'val_one'); vk = 'one origin';
if isempty(vt.mu), vt = pick(name, 'val_updated'); vk = 'updated monthly'; end
end

function s = safe(name)
s = regexprep(name, '[^A-Za-z0-9]+', '_');
s = regexprep(s, '_$', '');
end

function s = ifpre(name)
if strcmp(name, 'DLM'), s = '  [pre-declared]'; else, s = ''; end
end
