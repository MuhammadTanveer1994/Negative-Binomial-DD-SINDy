function S = plot_simple_train_valid(varargin)
%PLOT_SIMPLE_TRAIN_VALID  The simple view: each method fitted on all training months, then ONE
%   forecast from the end of training for every validation month (no validation count fed back).
%
%   S = plot_simple_train_valid()
%   S = plot_simple_train_valid('dd_model', 'c+A/cal', 'dlnm_model', 'DLM, mean_temp')
%
% Figures: simple_train_valid_ddsindy, simple_train_valid_dlnm, simple_train_valid_selected (both
% methods on one axis), and simple_metrics.csv.  Same rule for both methods.
opt = lyme_options(struct('folder', '', 'dd_model', 'selected', 'dlnm_model', 'DLM', 'outdir', '', ...
                          'visible', 'off', 'dpi', 200), varargin);
C = lyme_style();
T = lyme_read(opt.folder, 'ddsindy_trajectories');
D = lyme_read(opt.folder, 'dlnm_trajectories');
K = lyme_read(opt.folder, 'ddsindy_candidates');
obs = lyme_read(opt.folder, 'observed');
I = lyme_info(opt.folder);
if strcmpi(opt.dd_model, 'selected')
    ddm = K.model{K.selected == 1};
else
    ddm = K.model{find(strcmp(K.code, opt.dd_model) | strcmp(K.model, opt.dd_model), 1)};
end
code = K.code{strcmp(K.model, ddm)};
dlm = opt.dlnm_model;
dlab = strrep(dlm, '_', ' ');
if strcmp(dlm, 'DLM'), dlab = sprintf('DLM %s', strrep(I.dlnm_exposure, '_', ' ')); end
a = lyme_pick(T, strcmp(T.model, ddm) & strcmp(T.kind, 'fit'));
b = lyme_pick(T, strcmp(T.model, ddm) & strcmp(T.kind, 'val_one'));
c = lyme_pick(D, strcmp(D.model, dlm) & strcmp(D.kind, 'fit'));
e = lyme_pick(D, strcmp(D.model, dlm) & strcmp(D.kind, 'val_one'));
if isempty(c.mu)                       % models without an in-sample fit: their CV forecasts instead
    c = lyme_pick(D, strcmp(D.model, dlm) & strcmp(D.kind, 'cv'));
end
both = intersect(a.dn, c.dn);
sa = ismember(a.dn, both); sc = ismember(c.dn, both);
cap = 1.08*max(obs.cases);
title_all = sprintf(['Training: fit on %s - %s.   Retrospective validation: one forecast from %s for %s - %s\n' ...
                     'solid = training fit, dashed = validation forecast (same rule for both methods)'], ...
                    datestr(min(obs.dn), 'mmm yyyy'), datestr(I.last_training, 'mmm yyyy'), datestr(I.last_training, 'mmm yyyy'), ...
                    datestr(I.first_validation, 'mmm yyyy'), datestr(max(obs.dn), 'mmm yyyy'));
for view = {'ddsindy', 'dlnm', 'selected'}
    f = figure('Visible', opt.visible, 'Position', [50 50 1400 540]);
    ax = axes('Parent', f);
    lyme_record_axes(ax, obs, I, 'ymax', cap);
    hs = []; labs = {};
    if any(strcmp(view{1}, {'ddsindy', 'selected'}))
        hs(end + 1) = plot(a.dn, a.mu, '-', 'Color', C.acc2, 'LineWidth', 2); %#ok<AGROW>
        labs{end + 1} = sprintf('DD-SINDy %s: training fit from %s (RMSE %.1f on the %d months both fit)', code, ...
                                datestr(min(a.dn), 'yyyy'), lyme_rmse(a.y(sa), a.mu(sa)), numel(both)); %#ok<AGROW>
        hs(end + 1) = plot(b.dn, b.mu, '--', 'Color', C.acc2, 'LineWidth', 2.5); %#ok<AGROW>
        labs{end + 1} = sprintf('DD-SINDy %s: validation forecast (RMSE %.1f)', code, lyme_rmse(b.y, b.mu)); %#ok<AGROW>
    end
    if any(strcmp(view{1}, {'dlnm', 'selected'}))
        hs(end + 1) = plot(c.dn, c.mu, '-', 'Color', C.acc, 'LineWidth', 2); %#ok<AGROW>
        labs{end + 1} = sprintf('%s: training fit from %s (RMSE %.1f on the %d months both fit)', dlab, ...
                                datestr(min(c.dn), 'yyyy'), lyme_rmse(c.y(sc), c.mu(sc)), numel(both)); %#ok<AGROW>
        hs(end + 1) = plot(e.dn, e.mu, '--', 'Color', C.acc, 'LineWidth', 2.5); %#ok<AGROW>
        labs{end + 1} = sprintf('%s: validation forecast (RMSE %.1f)', dlab, lyme_rmse(e.y, e.mu)); %#ok<AGROW>
    end
    legend(hs, labs, 'Location', 'northwest', 'FontSize', 8, 'Interpreter', 'none');
    title(title_all, 'FontSize', 10);
    lyme_save(f, opt.outdir, ['simple_train_valid_' view{1}], opt.dpi);
    close(f);
end
S = struct('method', {'DD-SINDy', 'DLM'}, 'model', {ddm, dlm}, 'fit_months', {numel(a.mu), numel(c.mu)}, ...
           'fit_RMSE', {lyme_rmse(a.y, a.mu), lyme_rmse(c.y, c.mu)}, 'shared_months', {numel(both), numel(both)}, ...
           'fit_RMSE_shared', {lyme_rmse(a.y(sa), a.mu(sa)), lyme_rmse(c.y(sc), c.mu(sc))}, ...
           'validation_months', {numel(b.mu), numel(e.mu)}, 'validation_RMSE_one_origin', {lyme_rmse(b.y, b.mu), lyme_rmse(e.y, e.mu)});
fid = fopen(fullfile(opt.outdir, 'simple_metrics.csv'), 'w');
fprintf(fid, 'method,model,training_fit_months,training_fit_RMSE,shared_fit_months,training_fit_RMSE_shared,validation_months,validation_RMSE_one_origin\n');
for k = 1:2
    fprintf(fid, '%s,"%s",%d,%.4f,%d,%.4f,%d,%.4f\n', S(k).method, S(k).model, S(k).fit_months, S(k).fit_RMSE, ...
            S(k).shared_months, S(k).fit_RMSE_shared, S(k).validation_months, S(k).validation_RMSE_one_origin);
end
fclose(fid);
end
