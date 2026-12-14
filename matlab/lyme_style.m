function C = lyme_style()
%LYME_STYLE  The colours of the figures (as in the Python figures).
C.acc  = [34 110 140]/255;     % blue    DLM / training
C.acc2 = [193 102 45]/255;     % orange  DD-SINDy / validation
C.acc3 = [76 159 112]/255;     % green
C.acc4 = [123 75 148]/255;     % purple
C.grey = [0.6 0.6 0.6];
C.ink  = [0.07 0.07 0.07];
C.shade_hist = [0.88 0.88 0.88];
C.shade_train = [0.92 0.95 0.98];
C.shade_val = [0.98 0.92 0.85];
set(0, 'defaultaxesfontname', 'DejaVu Sans');     % a font both MATLAB and Octave find
set(0, 'defaulttextfontname', 'DejaVu Sans');
set(0, 'defaultaxesfontsize', 10);
% names such as D3_a or max_of_daily_max are printed as typed, never as TeX subscripts
for prop = {'defaulttextinterpreter', 'defaultlegendinterpreter', 'defaultaxesticklabelinterpreter'}
    try
        set(0, prop{1}, 'none');
    catch
    end
end
end
