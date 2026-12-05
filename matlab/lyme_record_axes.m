function lyme_record_axes(ax, obs, I, varargin)
%LYME_RECORD_AXES  The background of a record figure: memory history (grey), training (blue),
%   validation (orange), and the observed counts (black dots; open circles = 2009-2015 months
%   rebuilt from annual totals; open diamonds = provisional months).
%   Options: 'history_note', text for the grey band; 'ymax', the top of the y-axis.
opt = struct('history_note', '', 'ymax', 1.15*max(obs.cases), 'labels', true);
for k = 1:2:numel(varargin), opt.(varargin{k}) = varargin{k + 1}; end
C = lyme_style();
axes(ax); hold(ax, 'on');
x0 = min(obs.dn) - 15; x1 = max(obs.dn) + 20; y1 = opt.ymax;
xf = I.first_fitted - 15; xv = I.first_validation - 15;
yb = [-0.02 -0.02 1 1]*y1;
fill([x0 xf xf x0], yb, C.shade_hist, 'EdgeColor', 'none', 'HandleVisibility', 'off');
fill([xf xv xv xf], yb, C.shade_train, 'EdgeColor', 'none', 'HandleVisibility', 'off');
fill([xv x1 x1 xv], yb, C.shade_val, 'EdgeColor', 'none', 'HandleVisibility', 'off');
plot([xv xv], [-0.02*y1 y1], ':', 'Color', C.ink, 'HandleVisibility', 'off');
plot(obs.dn, obs.cases, '-', 'Color', C.ink, 'LineWidth', 1, 'HandleVisibility', 'off');
o = strcmp(obs.provenance, 'observed');
plot(obs.dn(o), obs.cases(o), '.', 'Color', C.ink, 'MarkerSize', 10, 'DisplayName', 'observed monthly cases');
r = strcmp(obs.provenance, 'reconstructed');
if any(r)
    plot(obs.dn(r), obs.cases(r), 'o', 'Color', C.ink, 'MarkerFaceColor', 'w', 'MarkerSize', 3.5, ...
         'DisplayName', 'reconstructed month (2009-2015, monthly split of annual totals)');
end
p = strcmp(obs.provenance, 'provisional');
if any(p)
    plot(obs.dn(p), obs.cases(p), 'd', 'Color', C.ink, 'MarkerFaceColor', 'w', 'MarkerSize', 6, ...
         'DisplayName', 'provisional count (may still rise)');
end
if opt.labels
    text(xv - 30, 0.96*y1, 'training', 'Color', C.acc, 'HorizontalAlignment', 'right', 'FontSize', 9);
    text(xv + 30, 0.96*y1, 'validation', 'Color', C.acc2, 'FontSize', 9);
end
if ~isempty(opt.history_note)
    text(x0 + 60, 0.55*y1, opt.history_note, 'Color', [0.35 0.35 0.35], 'FontSize', 8, 'VerticalAlignment', 'top');
end
xlim([x0 x1]); ylim([-0.02*y1 y1]);
set(ax, 'XTick', datenum(2009:2027, 1, 1));
datetick(ax, 'x', 'yyyy', 'keepticks', 'keeplimits');
ylabel('monthly cases'); box on; grid on;
end
