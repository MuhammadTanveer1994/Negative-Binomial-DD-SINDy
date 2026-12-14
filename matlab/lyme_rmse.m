function r = lyme_rmse(y, mu)
%LYME_RMSE  Root-mean-square error over the months where both are known.
ok = isfinite(y) & isfinite(mu);
if ~any(ok), r = NaN; else, r = sqrt(mean((y(ok) - mu(ok)).^2)); end
end
