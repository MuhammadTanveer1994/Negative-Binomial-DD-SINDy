function lyme_save(f, outdir, name, dpi)
%LYME_SAVE  <outdir>/<name>.png (dpi) and the editable <outdir>/<name>.fig.
if nargin < 4, dpi = 200; end
if ~exist(outdir, 'dir'), mkdir(outdir); end
set(f, 'PaperPositionMode', 'auto');
print(f, fullfile(outdir, [name '.png']), '-dpng', sprintf('-r%d', dpi));
try
    savefig(f, fullfile(outdir, [name '.fig']));
catch err
    warning('lyme:fig', 'could not write %s.fig (%s)', name, err.message);
end
end
