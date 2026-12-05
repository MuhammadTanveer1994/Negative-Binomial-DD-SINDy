function h = lyme_segments(dn, mu, varargin)
%LYME_SEGMENTS  plot(dn, mu, ...) with a break wherever months are missing (gap > 40 days);
%   returns the handle of the first segment (for the legend).
[dn, i] = sort(dn(:)); mu = mu(:); mu = mu(i);
cut = [0; find(diff(dn) > 40); numel(dn)];
h = [];
for k = 1:numel(cut) - 1
    j = cut(k) + 1:cut(k + 1);
    hk = plot(dn(j), mu(j), varargin{:});
    if k == 1, h = hk; else, set(hk, 'HandleVisibility', 'off'); end
end
end
