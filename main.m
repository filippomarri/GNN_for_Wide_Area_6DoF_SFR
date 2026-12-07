%% Illustrative Example for the thesis: "Graph Neural Network for Wide Area 6DoF Sound Field Reconstruction"
clearvars;
close all;
clc;

% HERE IS WHERE YOU CAN SELECT THE SOURCES!
SOURCE_NAME_1 = 'S1'; % Source (S0, S1, S2, S3, S4)
SOURCE_NAME_2 = 'S4'; % Source (S0, S1, S2, S3, S4, 0 if you want just a single source).

% Check
if ~any(strcmpi(SOURCE_NAME_1, {'S0', 'S1', 'S2', 'S3', 'S4'}))
    error('Wrong selection for SOURCE_NAME_1 ("%s"). Possible valid values are: S0, S1, S2, S3, S4.', SOURCE_NAME_1);
end

if ~any(strcmpi(SOURCE_NAME_2, {'S0', 'S1', 'S2', 'S3', 'S4', '0'}))
    error('Wrong selection for SOURCE_NAME_2 ("%s"). Possible valid values are: S0, S1, S2, S3, S4, or "0".', SOURCE_NAME_2);
end
%% Parameters Configuration
CFG = struct();

% Paths
CFG.MODEL_PATH      = 'GNN_weights.mat';
CFG.ARVEDI_BASE_DIR = 'Dataset/arvedi_auditorium_dataset_reduced/';
CFG.DRY_SIG_1 = 'Dataset/EARS Dataset/p002_emo_adoration_sentences.wav';
CFG.DRY_SIG_2 = 'Dataset/EARS Dataset/p010_emo_cuteness_sentences.wav';
CFG.AUDIO_OUT_DIR = fullfile(pwd, 'Audio results');

CFG.FS = 16000;
CFG.WIN_LEN = 512;
CFG.HOP = CFG.WIN_LEN/4;
CFG.NFFT = 512;
CFG.DIRAC_SMOOTH_ALPHA = 0.2;
CFG.DIRAC_SH_NORM = "N3D"; 

KNOWN_NODES = {
    'A101';
    'A109';
    'A403';
    'A507';
    'A416'
};
QUERY_NODES = {
    'A301';
    'A206';
};

%% Model loading
if ~exist(CFG.MODEL_PATH, 'file')
    error('Model not found: %s.', CFG.MODEL_PATH);
end

model_data = load(CFG.MODEL_PATH, 'params', 'CFG','history');
% Training saves learnable parameters as dlarray objects. Inference uses
% numeric arrays, avoiding release-dependent mixed dlarray matrix products.
params = numeric_parameters(model_data.params);
CFG_TRAIN = model_data.CFG; 

% All the structural parameters come from the training
train_fields = fieldnames(CFG_TRAIN);
for k = 1:numel(train_fields)
    campo = train_fields{k};
    if ~isfield(CFG, campo)
        CFG.(campo) = CFG_TRAIN.(campo);
    end
end

%% Dry Signals loading
% Dry Signal 1
if ~exist(CFG.DRY_SIG_1, 'file'), error('File not found: %s', CFG.DRY_SIG_1); end
[drySig1, fsDry1] = audioread(CFG.DRY_SIG_1);
if size(drySig1, 2) > 1, drySig1 = mean(drySig1, 2); end
drySig1 = drySig1(:);
if fsDry1 ~= CFG.FS, drySig1 = resample(drySig1, CFG.FS, fsDry1); drySig1 = drySig1(:); end

% No longer than 30 seconds
max_samples = 30 * CFG.FS;
if length(drySig1) > max_samples, drySig1 = drySig1(1:max_samples); end
lenD1 = length(drySig1);

% Dry Signal 2
if ~strcmpi(string(SOURCE_NAME_2), "0")
    if ~exist(CFG.DRY_SIG_2, 'file'), error('File not found: %s', CFG.DRY_SIG_2); end
    [drySig2, fsDry2] = audioread(CFG.DRY_SIG_2);
    if size(drySig2, 2) > 1, drySig2 = mean(drySig2, 2); end
    drySig2 = drySig2(:);
    if fsDry2 ~= CFG.FS, drySig2 = resample(drySig2, CFG.FS, fsDry2); drySig2 = drySig2(:); end
    
    if length(drySig2) > max_samples, drySig2 = drySig2(1:max_samples); end
    lenD2 = length(drySig2);
else
    lenD2 = 0; 
end

maxD = max(lenD1, lenD2);

% Zero-padding e normalizzazione
drySig1 = [drySig1; zeros(maxD - lenD1, 1)];
drySig1 = drySig1 / (max(abs(drySig1)) + 1e-12);

if ~strcmpi(string(SOURCE_NAME_2), "0")
    drySig2 = [drySig2; zeros(maxD - lenD2, 1)];
    drySig2 = drySig2 / (max(abs(drySig2)) + 1e-12);
end

%% Arvedi signals loading
all_nodes = [KNOWN_NODES; QUERY_NODES];
N_tot = size(all_nodes, 1);
M = size(KNOWN_NODES, 1);
Q = size(QUERY_NODES, 1);

foa_rirs_1 = cell(N_tot, 1);
foa_rirs_2 = cell(N_tot, 1);
mic_centers = zeros(N_tot, 3);

pos_path = fullfile(CFG.ARVEDI_BASE_DIR, 'pos_receivers.csv');
opts = detectImportOptions(pos_path, 'Delimiter', ';');
opts.VariableNamingRule = 'preserve'; 
pos_table = readtable(pos_path, opts);

for i = 1:N_tot
    hom_id  = all_nodes{i};
    idx_mic = find(strcmp(pos_table.mic, hom_id));
    if isempty(idx_mic), error('Coordinates not found in the CSV file: %s', hom_id); end
    
    capsule_data = table2array(pos_table(idx_mic, 5:28));
    cap_pos = reshape(capsule_data, 3, 8)';
    mic_centers(i, :) = table2array(pos_table(idx_mic, 2:4)); 
    
    % RIR Source 1
    rir_path_1 = fullfile(CFG.ARVEDI_BASE_DIR, sprintf('rirs/rir-%s-%s.wav', SOURCE_NAME_1, hom_id));
    raw_rir_1 = audioread(rir_path_1);
    foa_rirs_1{i} = resample(encode_raw_to_foa(raw_rir_1, cap_pos), CFG.FS, 48000);
    
    % RIR Source 2
    if ~strcmpi(string(SOURCE_NAME_2), "0")
        rir_path_2 = fullfile(CFG.ARVEDI_BASE_DIR, sprintf('rirs/rir-%s-%s.wav', SOURCE_NAME_2, hom_id));
        raw_rir_2 = audioread(rir_path_2);
        foa_rirs_2{i} = resample(encode_raw_to_foa(raw_rir_2, cap_pos), CFG.FS, 48000);
    end
end

mic_pos_known = mic_centers(1:M, :);
mic_pos_query = mic_centers(M+1:end, :);

%% Convolution and FOA Preparation
lenR1 = size(foa_rirs_1{1}, 1);
if ~strcmpi(string(SOURCE_NAME_2), "0")
    lenR2 = size(foa_rirs_2{1}, 1);
else
    lenR2 = 0;
end

out_len = max(maxD + lenR1 - 1, maxD + lenR2 - 1);

rec_known = zeros(out_len, 4, M, 'single');
rec_query = zeros(out_len, 4, Q, 'single');

% FFT convolution of all four FOA channels at once, reusing each source FFT.
nConv = 2^nextpow2(out_len);
drySpec1 = fft(drySig1, nConv);
if lenD2 > 0, drySpec2 = fft(drySig2, nConv); end
for i = 1:N_tot
    mixed = real(ifft(fft(foa_rirs_1{i}, nConv, 1) .* drySpec1, [], 1));
    if lenD2 > 0
        mixed = mixed + real(ifft(fft(foa_rirs_2{i}, nConv, 1) .* drySpec2, [], 1));
    end
    if i <= M
        rec_known(:,:,i) = single(mixed(1:out_len,:));
    else
        rec_query(:,:,i-M) = single(mixed(1:out_len,:));
    end
end

max_known = max(abs(rec_known(:)));
max_query = max(abs(rec_query(:)));
norm_factor = max(max_known, max_query) + 1e-12;
rec_known = rec_known / norm_factor;
rec_query = rec_query / norm_factor;

%% OLA Predictions
% The measured query signal is the ground truth, including its full tail.
x_gt_time = rec_query;
L_total = size(rec_query, 1); 
x_pred_time = zeros(L_total, 4, Q, 'single');

for q = 1:Q
    q_pos = mic_pos_query(q, :);
    
    fprintf('\n--- Processing query %d/%d ---\n', q, Q);
    
    % GNN
    x_pred_q = predict_gnn_query_ola(rec_known, mic_pos_known, q_pos, params, CFG, 4.0, false, 'GNN');
    
    x_pred_time(:, :, q) = x_pred_q;
end


%% Diagnostic plots
plot_reconstruction_diagnostics(rec_known, x_pred_time, x_gt_time, ...
    QUERY_NODES, CFG);

%% Audio Signals generation
if ~exist(CFG.AUDIO_OUT_DIR, 'dir'), mkdir(CFG.AUDIO_OUT_DIR); end

% Render all positions first so every exported signal can share one gain.
binaural_gt = cell(Q, 1);
binaural_pred = cell(Q, 1);
peak = max([max(abs(x_gt_time(:))), max(abs(x_pred_time(:)))]);
for q = 1:Q
    binaural_gt{q} = shc_to_binaural(struct('X', x_gt_time(:,:,q), 'Fs', CFG.FS));
    binaural_pred{q} = shc_to_binaural(struct('X', x_pred_time(:,:,q), 'Fs', CFG.FS));
    peak = max([peak, max(abs(binaural_gt{q}(:))), max(abs(binaural_pred{q}(:)))]);
end
% A single peak gain preserves inter-channel, GT/prediction and spatial
% level differences. Leave a small margin below full scale.
gain = 0.99 / max(double(peak), 1e-12);
for q = 1:Q
    q_name = QUERY_NODES{q, 1};
    audiowrite(fullfile(CFG.AUDIO_OUT_DIR, sprintf('%s_GT_binaural.wav', q_name)), binaural_gt{q} * gain, CFG.FS);
    audiowrite(fullfile(CFG.AUDIO_OUT_DIR, sprintf('%s_GNN_binaural_pred.wav', q_name)), binaural_pred{q} * gain, CFG.FS);
    audiowrite(fullfile(CFG.AUDIO_OUT_DIR, sprintf('%s_GT_FOA.wav', q_name)), x_gt_time(:,:,q) * gain, CFG.FS);
    audiowrite(fullfile(CFG.AUDIO_OUT_DIR, sprintf('%s_GNN_FOA_pred.wav', q_name)), x_pred_time(:,:,q) * gain, CFG.FS);
end

fprintf('\nOpen the "Audio Results" folder and the reconstruction will be there!\n');

%% Functions
function foa_sig = encode_raw_to_foa(raw_sig, cap_pos)
    cap_pos = cap_pos - mean(cap_pos, 1);
    [az, el, ~] = cart2sph(cap_pos(:,1), cap_pos(:,2), cap_pos(:,3));
    colat = pi/2 - el;
    Y = compute_real_sh_matrix(1, az, colat); 
    enc_matrix = pinv(Y); 
    foa_sig = (enc_matrix * raw_sig')';
end


function value = numeric_parameters(value)
    if isa(value, 'dlarray')
        value = gather(extractdata(value));
    elseif isstruct(value)
        names = fieldnames(value);
        for i = 1:numel(value)
            for k = 1:numel(names)
                value(i).(names{k}) = numeric_parameters(value(i).(names{k}));
            end
        end
    elseif iscell(value)
        for k = 1:numel(value)
            value{k} = numeric_parameters(value{k});
        end
    end
end
