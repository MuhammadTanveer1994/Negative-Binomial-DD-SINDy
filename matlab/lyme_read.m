function T = lyme_read(folder, name)
%LYME_READ  One table of results/figure_data/ as a struct of columns.
%   T = lyme_read(folder, 'ddsindy_trajectories')
%   folder is the results folder (the one that holds figure_data/).  Numeric columns become
%   double vectors, the others cell arrays of strings; a Date column (yyyy-mm-dd) also gives
%   T.dn, its datenum.  Works in MATLAB R2016b or later and in GNU Octave.
file = fullfile(folder, 'figure_data', [name '.csv']);
fid = fopen(file, 'r');
if fid < 0
    error('lyme:file', 'cannot open %s: run the Python analysis (run_all.py or notebook 04) first', file);
end
header = fgetl(fid);
names = strsplit(strtrim(header), ',');
C = textscan(fid, repmat('%q', 1, numel(names)), 'Delimiter', ',', 'ReturnOnError', false);
fclose(fid);
T = struct();
for k = 1:numel(names)
    col = C{k};
    nm = matlab.lang.makeValidName(names{k});
    num = str2double(col);
    blank = cellfun(@isempty, col) | strcmpi(col, 'nan');
    if all(~isnan(num) | blank)
        T.(nm) = num;
    else
        T.(nm) = col;
    end
end
if isfield(T, 'Date')
    T.dn = datenum(T.Date, 'yyyy-mm-dd');
end
end
