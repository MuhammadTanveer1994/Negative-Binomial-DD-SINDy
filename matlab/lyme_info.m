function I = lyme_info(folder)
%LYME_INFO  The run's key facts (run_info.csv) as a struct: dates as datenums, numbers as doubles.
T = lyme_read(folder, 'run_info');
I = struct();
for k = 1:numel(T.item)
    v = T.value{k};
    n = str2double(v);
    if ~isnan(n)
        I.(T.item{k}) = n;
    elseif ~isempty(regexp(v, '^\d{4}-\d{2}-\d{2}$', 'once'))
        I.(T.item{k}) = datenum(v, 'yyyy-mm-dd');
    else
        I.(T.item{k}) = v;
    end
end
end
