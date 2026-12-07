function [X, fvec, tvec] = stft_mics_fast(x, fs, winLen, hop, nfft)
%STFT_MICS_FAST One-sided STFT, with frames and channels transformed in batches.
    [Ns, C, M] = size(x);
    nFrames = 1 + floor((Ns - winLen) / hop);
    assert(nFrames > 0 && mod(nfft,2) == 0 && nfft >= winLen, ...
        'STFT requires a full window and an even NFFT >= WIN_LEN.');
    F = nfft/2 + 1;
    X = complex(zeros(F, nFrames, C, M, 'single'));
    win = single(hann(winLen, 'periodic'));
    % Limit temporary memory independently of recording duration.
    framesPerBatch = 256;
    for first = 1:framesPerBatch:nFrames
        frames = first:min(first + framesPerBatch - 1, nFrames);
        idx = (1:winLen)' + (frames - 1)*hop;
        samples = reshape(single(x(idx(:),:,:)), winLen, numel(frames), C, M);
        spec = fft(samples .* reshape(win, [], 1, 1, 1), nfft, 1);
        X(:,frames,:,:) = spec(1:F,:,:,:);
    end
    fvec = (0:F-1)' * fs / nfft;
    tvec = ((0:nFrames-1) * hop + winLen/2) / fs;
end
