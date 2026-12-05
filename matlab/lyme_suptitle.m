function lyme_suptitle(f, str, fontsize)
%LYME_SUPTITLE  A title centred above all the panels of figure f (MATLAB and Octave).
if nargin < 3, fontsize = 11; end
ax = axes('Parent', f, 'Position', [0 0.955 1 0.04], 'Visible', 'off', 'XLim', [0 1], 'YLim', [0 1]);
text(0.5, 0.5, str, 'Parent', ax, 'HorizontalAlignment', 'center', 'FontSize', fontsize, 'FontWeight', 'bold');
end
