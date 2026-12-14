function opt = lyme_options(opt, args)
%LYME_OPTIONS  Name-value pairs into an options struct (unknown names are an error).
if mod(numel(args), 2), error('lyme:options', 'options come in name-value pairs'); end
for k = 1:2:numel(args)
    name = args{k};
    if ~isfield(opt, name), error('lyme:options', 'unknown option %s', name); end
    opt.(name) = args{k + 1};
end
if isempty(opt.folder)
    here = fileparts(mfilename('fullpath'));
    opt.folder = fullfile(here, '..', 'results');
end
if isempty(opt.outdir), opt.outdir = fullfile(opt.folder, 'matlab_figures'); end
end
