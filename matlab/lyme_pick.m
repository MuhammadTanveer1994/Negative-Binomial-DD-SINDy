function S = lyme_pick(T, mask)
%LYME_PICK  The rows `mask` of every column of a table read by lyme_read.
S = struct();
f = fieldnames(T);
for k = 1:numel(f)
    v = T.(f{k});
    S.(f{k}) = v(mask);
end
end
