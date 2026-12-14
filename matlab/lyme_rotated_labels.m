function lyme_rotated_labels(ax, x, labels, fontsize)
%LYME_ROTATED_LABELS  Tick labels written vertically below the x-axis (works in MATLAB and Octave,
%   whose 'XTickLabelRotation' is not drawn by every version).
if nargin < 4, fontsize = 6; end
set(ax, 'XTick', x, 'XTickLabel', {});
yl = get(ax, 'YLim');
for k = 1:numel(x)
    text(x(k), yl(1) - 0.01*diff(yl), labels{k}, 'Parent', ax, 'Rotation', 90, 'HorizontalAlignment', 'right', ...
         'VerticalAlignment', 'middle', 'FontSize', fontsize, 'Interpreter', 'none');
end
end
