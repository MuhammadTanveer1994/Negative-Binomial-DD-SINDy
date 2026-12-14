function make_matlab_figures(folder, varargin)
%MAKE_MATLAB_FIGURES  Every MATLAB figure, in one call.
%
%   make_matlab_figures                       % reads ../results (next to this folder)
%   make_matlab_figures('C:\path\to\results')
%   make_matlab_figures(folder, 'visible', 'on')
%
% Reads the CSV files that the Python analysis wrote to <results>/figure_data/ (run_all.py, or
% notebook 04) and writes PNG and editable .fig files, with metrics CSVs, to
% <results>/matlab_figures/.  Nothing is refitted.  MATLAB R2016b or later, or GNU Octave 6+.
if nargin < 1 || isempty(folder)
    folder = fullfile(fileparts(mfilename('fullpath')), '..', 'results');
end
args = [{'folder', folder}, varargin];
t0 = tic;
plot_ddsindy_train_valid(args{:}, 'models', 'all');
fprintf('DD-SINDy figures done (%.0f s)\n', toc(t0));
plot_dlnm_train_valid(args{:}, 'models', 'all');
fprintf('DLM figures done (%.0f s)\n', toc(t0));
plot_comparison_train_valid(args{:});
plot_simple_train_valid(args{:});
fprintf('comparison figures done (%.0f s)\n', toc(t0));
plot_memory_window(args{:});
fprintf('memory-window figures done (%.0f s)\n', toc(t0));
plot_ticks(args{:});
plot_joint_ticks(args{:});                     % only when run_joint.py has written its figure data
fprintf('tick figures done (%.0f s); everything in %s\n', toc(t0), fullfile(folder, 'matlab_figures'));
end
