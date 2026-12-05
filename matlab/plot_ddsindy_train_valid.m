function M = plot_ddsindy_train_valid(varargin)
%PLOT_DDSINDY_TRAIN_VALID  The complete record of DD-SINDy candidates, Jan 2009 - May 2026.
%
%   M = plot_ddsindy_train_valid()                              % the selected model
%   M = plot_ddsindy_train_valid('models', 'all')               % every candidate, one figure each
%   M = plot_ddsindy_train_valid('models', {'c+A/cal', 'M0'})   % by code (or full name)
%
% Reads results/figure_data/ (ddsindy_trajectories, ddsindy_candidates, observed, run_info),
% written by the Python analysis, and draws for each requested candidate: the observed counts,
% the fit on all training months (in-sample), the rolling-origin CV forecasts, the validation
% forecasts (rolling 6-month origins, and one forecast from the end of training) and, for the
% selected model, the free-running recursion from its first fitted month.  It also draws every
% candidate in small panels (ddsindy_train_valid_all_p<k>), the validation overlay with the
% training vs validation RMSE of every candidate (ddsindy_validation_overlay), and writes the
% metrics to ddsindy_candidate_metrics.csv.  Nothing is refitted.
%
% A candidate other than the selected one is a post-hoc display: choosing one because it does
% best on the validation months would turn those months into training data.
%
% Options: 'folder' (the results folder; default ../results next to this file), 'models',
%          'outdir' (default <folder>/matlab_figures), 'visible' ('off'), 'dpi' (200),
%          'overview' (true), 'overlay' (true)
opt = lyme_options(struct('folder', '', 'models', 'selected', 'outdir', '', 'visible', 'off', ...
                          'dpi', 200, 'overview', true, 'overlay', true), varargin);
C = lyme_style();
T = lyme_read(opt.folder, 'ddsindy_trajectories');
K = lyme_read(opt.folder, 'ddsindy_candidates');
obs = lyme_read(opt.folder, 'observed');
I = lyme_info(opt.folder);
[~, order] = sort(K.cv_rmse);
codes = K.code(order); names = K.model(order);
sel = K.model{K.selected == 1};
cap = 1.3*max(obs.cases);
pick = @(name, kind) lyme_pick(T, strcmp(T.model, name) & strcmp(T.kind, kind));

% ---- metrics of every candidate ------------------------------------------------------------
M = struct('code', {}, 'model', {}, 'selected', {}, 'fit_RMSE', {}, 'cv_RMSE', {}, ...
           'val_rolling_RMSE', {}, 'val_one_RMSE', {}, 'feedback_gain', {});
for k = 1:numel(names)
    j = find(strcmp(K.model, names{k}));
    M(end + 1) = struct('code', codes{k}, 'model', names{k}, 'selected', strcmp(names{k}, sel), ...
                        'fit_RMSE', K.fit_rmse(j), 'cv_RMSE', K.cv_rmse(j), 'val_rolling_RMSE', K.val_rolling_rmse(j), ...
                        'val_one_RMSE', K.val_one_rmse(j), 'feedback_gain', K.feedback_gain(j)); %#ok<AGROW>
end
if ~exist(opt.outdir, 'dir'), mkdir(opt.outdir); end
fid = fopen(fullfile(opt.outdir, 'ddsindy_candidate_metrics.csv'), 'w');
fprintf(fid, 'code,model,selected,fit_RMSE,cv_RMSE,val_rolling_RMSE,val_one_RMSE,feedback_gain\n');
for k = 1:numel(M)
    fprintf(fid, '%s,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f\n', M(k).code, M(k).model, M(k).selected, M(k).fit_RMSE, ...
            M(k).cv_RMSE, M(k).val_rolling_RMSE, M(k).val_one_RMSE, M(k).feedback_gain);
end
fclose(fid);

% ---- one record per requested candidate ---------------------------------------------------------
if ischar(opt.models) && strcmpi(opt.models, 'all')
    want = names;
elseif ischar(opt.models) && strcmpi(opt.models, 'selected')
    want = {sel};
else
    want = cellstr(opt.models);
    want(strcmpi(want, 'selected')) = {sel};
end
for k = 1:numel(want)
    j = find(strcmp(codes, want{k}) | strcmp(names, want{k}), 1);
    if isempty(j), warning('lyme:model', 'no candidate %s', want{k}); continue; end
    name = names{j}; code = codes{j};
    f = figure('Visible', opt.visible, 'Position', [50 50 1400 540]);
    ax = axes('Parent', f);
    lyme_record_axes(ax, obs, I, 'ymax', cap, 'history_note', sprintf('memory history only:\nno month can be fitted\nbefore %s', datestr(I.first_fitted, 'mmm yyyy')));
    hs = []; labs = {};
    if strcmp(name, sel)
        fr = pick(name, 'free_running');
        hs(end + 1) = plot(fr.dn, fr.mu, '-', 'Color', C.acc4, 'LineWidth', 1); %#ok<AGROW>
        labs{end + 1} = sprintf('free-running recursion from %s (diagnostic)', datestr(fr.dn(1), 'mmm yyyy')); %#ok<AGROW>
    end
    ft = pick(name, 'fit'); cv = pick(name, 'cv'); vr = pick(name, 'val_rolling'); vo = pick(name, 'val_one');
    hs(end + 1) = plot(ft.dn, ft.mu, ':', 'Color', C.acc3, 'LineWidth', 2);
    labs{end + 1} = sprintf('fit on all training months, %s - %s (in-sample), RMSE %.1f', datestr(ft.dn(1), 'mmm yyyy'), ...
                            datestr(ft.dn(end), 'mmm yyyy'), lyme_rmse(ft.y, ft.mu));
    hs(end + 1) = lyme_segments(cv.dn, cv.mu, '-', 'Color', C.acc3, 'LineWidth', 1.5);
    labs{end + 1} = sprintf('training period: rolling-origin CV forecasts (%d mo), RMSE %.1f', numel(cv.mu), lyme_rmse(cv.y, cv.mu));
    hs(end + 1) = plot(vr.dn, vr.mu, '-', 'Color', C.acc3, 'LineWidth', 3);
    labs{end + 1} = sprintf('retrospective validation: rolling 6-month origins (%d mo), RMSE %.1f', numel(vr.mu), lyme_rmse(vr.y, vr.mu));
    hs(end + 1) = plot(vo.dn, vo.mu, '--', 'Color', C.acc3, 'LineWidth', 2);
    labs{end + 1} = sprintf('retrospective validation: one forecast from %s, RMSE %.1f', datestr(I.last_training, 'mmm yyyy'), lyme_rmse(vo.y, vo.mu));
    legend(hs, labs, 'Location', 'northwest', 'FontSize', 8, 'Interpreter', 'none');
    if strcmp(name, sel)
        tag = 'selected (lowest CV RMSE that passes the stability gate)';
    else
        tag = 'shown for comparison (not the selected model)';
    end
    title(sprintf('%s  -  %s', name, tag), 'Interpreter', 'none');
    lyme_save(f, opt.outdir, ['ddsindy_train_valid_' safe(code)], opt.dpi);
    close(f);
end

% ---- every candidate in small panels ---------------------------------------------------------------
if opt.overview
    per = 8; pages = ceil(numel(names)/per);
    for p = 1:pages
        f = figure('Visible', opt.visible, 'Position', [50 50 1500 1100]);
        idx = (p - 1)*per + 1:min(p*per, numel(names));
        for q = 1:numel(idx)
            name = names{idx(q)};
            ax = subplot(4, 2, q);
            lyme_record_axes(ax, obs, I, 'ymax', cap, 'labels', false);
            ft = pick(name, 'fit'); cv = pick(name, 'cv'); vr = pick(name, 'val_rolling');
            colr = C.acc3; if strcmp(name, sel), colr = C.acc2; end
            plot(ft.dn, ft.mu, ':', 'Color', colr, 'LineWidth', 1.2);
            lyme_segments(cv.dn, cv.mu, '-', 'Color', colr, 'LineWidth', 1);
            plot(vr.dn, vr.mu, '-', 'Color', colr, 'LineWidth', 2);
            peak = max([cv.mu; vr.mu]);
            extra = ''; if peak > cap, extra = sprintf('; peak %s off scale', commas(peak)); end
            title(sprintf('%s%s\nRMSE: fit %.1f, CV %.1f, validation %.1f%s', name, ifsel(name, sel), lyme_rmse(ft.y, ft.mu), ...
                          lyme_rmse(cv.y, cv.mu), lyme_rmse(vr.y, vr.mu), extra), 'Interpreter', 'none', 'FontSize', 8);
            set(ax, 'FontSize', 7); ylabel('');
        end
        annotation(f, 'textbox', [0.05 0.0 0.9 0.03], 'String', ['Dotted: fit on all training months; thin: rolling-origin ' ...
                   'CV forecasts; thick: rolling 6-month validation forecasts.  Grey: memory history only.  ' ...
                   'Candidates sorted by CV RMSE; y-axis cut at 1.3 x the largest observed month.'], ...
                   'EdgeColor', 'none', 'FontSize', 8, 'HorizontalAlignment', 'center');
        lyme_save(f, opt.outdir, sprintf('ddsindy_train_valid_all_p%d', p), opt.dpi);
        close(f);
    end
end

% ---- the validation overlay and training vs validation RMSE -------------------------------------
if opt.overlay
    f = figure('Visible', opt.visible, 'Position', [50 50 1500 620]);
    ax = subplot(1, 2, 1); hold(ax, 'on');
    v = obs.dn >= I.first_validation;
    hs = plot(obs.dn(v), obs.cases(v), '.-', 'Color', C.ink, 'LineWidth', 1.6, 'MarkerSize', 12);
    labs = {'observed'};
    [~, best] = sort([M.val_rolling_RMSE]);
    show = unique([find(strcmp({M.model}, sel)), find(strncmp({M.model}, 'M0', 2)), best(1:min(8, end))], 'stable');
    cmap = lines(numel(names));
    vcap = 1.35*max(obs.cases(v)); off = {};
    for k = 1:numel(names)
        vr = pick(names{k}, 'val_rolling');
        lw = 0.6; colr = cmap(k, :);
        if strcmp(names{k}, sel), lw = 3; colr = C.acc2; end
        h = plot(vr.dn, vr.mu, '-', 'Color', colr, 'LineWidth', lw);
        if any(show == k)
            hs(end + 1) = h; labs{end + 1} = sprintf('%s  (RMSE %.1f)', codes{k}, M(k).val_rolling_RMSE); %#ok<AGROW>
        end
        if max(vr.mu) > vcap, off{end + 1} = sprintf('%s %s', codes{k}, commas(max(vr.mu))); end %#ok<AGROW>
    end
    ylim([0 vcap]); xlim([I.first_validation - 20, max(obs.dn) + 20]);
    set(ax, 'XTick', datenum(2023:2026, 1, 1)); datetick(ax, 'x', 'yyyy', 'keepticks', 'keeplimits');
    legend(hs, labs, 'Location', 'northwest', 'FontSize', 7, 'Interpreter', 'none');
    t = sprintf('Validation, %s - %s: rolling 6-month origins', datestr(I.first_validation, 'mmm yyyy'), datestr(max(obs.dn), 'mmm yyyy'));
    if ~isempty(off)
        more = ''; if numel(off) > 3, more = sprintf(' and %d more', numel(off) - 3); end
        t = sprintf('%s\noff scale (peak): %s%s', t, strjoin(off(1:min(3, end)), ', '), more);
    end
    title(t, 'FontSize', 9, 'Interpreter', 'none'); ylabel('monthly cases'); grid on; box on;
    ax = subplot(1, 2, 2);
    r = [[M.cv_RMSE]' [M.val_rolling_RMSE]'];
    rcap = 3*max(r(:, 1));
    b = bar(ax, min(r, rcap), 'grouped');
    set(b(1), 'FaceColor', C.acc); set(b(2), 'FaceColor', [0.85 0.55 0.25]);
    set(ax, 'FontSize', 7, 'XLim', [0 numel(M) + 1], 'YLim', [0 1.05*rcap]);
    lyme_rotated_labels(ax, 1:numel(M), codes, 5.5);
    ylabel('RMSE (cases)');
    title(sprintf(['CV vs validation RMSE by candidate (selected: %s)\nblue: CV (%d mo); orange: ' ...
                   'validation, rolling (%d mo); cut at %.0f'], codes{strcmp(names, sel)}, I.cv_months, ...
                   I.validation_months, rcap), 'FontSize', 9, 'Interpreter', 'none');
    grid on; box on;
    pos = get(ax, 'Position'); set(ax, 'Position', [pos(1) pos(2) + 0.12 pos(3) pos(4) - 0.12]);
    lyme_save(f, opt.outdir, 'ddsindy_validation_overlay', opt.dpi);
    close(f);
end
end

function s = safe(code)
s = regexprep(code, '[^A-Za-z0-9]+', '_');
end

function s = ifsel(name, sel)
if strcmp(name, sel), s = '  [selected]'; else, s = ''; end
end

function s = commas(v)
s = sprintf('%.0f', v);
n = numel(s);
for k = n - 3:-3:1, s = [s(1:k) ',' s(k + 1:end)]; end
end
