function plot_reconstruction_diagnostics(input, pred, gt, queryNames, cfg)
% Compare channel 0 spectrograms and time-averaged FOA directional energy.
    [Xin, f, t] = stft_mics_fast(input(:,1,1), cfg.FS, cfg.WIN_LEN, cfg.HOP, cfg.NFFT);
    [az, el] = meshgrid(linspace(-pi, pi, 73), linspace(-pi/2, pi/2, 37));
    Y = compute_real_sh_matrix(1, az(:), pi/2 - el(:));
    for q = 1:size(gt,3)
        Xgt = stft_mics_fast(gt(:,1,q), cfg.FS, cfg.WIN_LEN, cfg.HOP, cfg.NFFT);
        Xpred = stft_mics_fast(pred(:,1,q), cfg.FS, cfg.WIN_LEN, cfg.HOP, cfg.NFFT);
        ref = max([abs(Xin(:)); abs(Xgt(:)); abs(Xpred(:)); single(1e-12)]);
        % A common reference makes levels comparable across all three panels.
        spectra = {Xin, Xgt, Xpred};
        labels = {'Input, known microphone 1', 'Ground truth', 'GNN reconstruction'};
        figure('Name', ['STFT - ' queryNames{q}], 'Color', 'w');
        tiledlayout(3,1, 'TileSpacing','compact');
        for k = 1:3
            nexttile;
            imagesc(t, f/1000, 20*log10(max(abs(spectra{k})/ref, 1e-6)));
            axis xy; clim([-80 0]); colorbar;
            ylabel('Frequency (kHz)'); title([labels{k} ' - channel 0']);
        end
        xlabel('Time (s)');
        % The covariance evaluates mean |Y*a(t)|^2 without materializing
        % a direction-by-sample signal.
        a = double(gt(:,:,q)); b = double(pred(:,:,q));
        Rgt = (a' * a) / size(a,1); Rpred = (b' * b) / size(b,1);
        egt = max(sum((Y * Rgt).*Y, 2), 0);
        epred = max(sum((Y * Rpred).*Y, 2), 0);
        % Normalize independently to compare directionality rather than level.
        if max(egt) > 0, egt = egt / max(egt); end
        if max(epred) > 0, epred = epred / max(epred); end
        difference = epred - egt;
        figure('Name', ['Directional energy - ' queryNames{q}], 'Color', 'w');
        tiledlayout(1,3, 'TileSpacing','compact');
        energies = {egt, epred}; labels = {'Ground truth', 'GNN reconstruction'};
        for k = 1:2
            radius = reshape(energies{k}, size(az));
            ax = nexttile;
            surf(ax, radius.*cos(el).*cos(az), radius.*cos(el).*sin(az), ...
                radius.*sin(el), radius, 'EdgeColor','none');
            axis(ax, 'equal'); xlim(ax, [-1 1]); ylim(ax, [-1 1]); zlim(ax, [-1 1]);
            clim(ax, [0 1]); colorbar(ax); view(ax, 35,25); grid(ax, 'on');
            xlabel(ax, 'x'); ylabel(ax, 'y'); zlabel(ax, 'z'); title(ax, labels{k});
        end
        % Radius is absolute error; color shows its sign (prediction - GT).
        delta = reshape(difference, size(az));
        radius = abs(delta);
        ax = nexttile;
        surf(ax, radius.*cos(el).*cos(az), radius.*cos(el).*sin(az), ...
            radius.*sin(el), delta, 'EdgeColor','none');
        axis(ax, 'equal'); xlim(ax, [-1 1]); ylim(ax, [-1 1]); zlim(ax, [-1 1]);
        clim(ax, [-1 1]);
        n = 128;
        colormap(ax, [linspace(0,1,n)' linspace(0,1,n)' ones(n,1); ...
                      ones(n,1) linspace(1,0,n)' linspace(1,0,n)']);
        cb = colorbar(ax); cb.Label.String = 'Normalized prediction - GT';
        view(ax, 35,25); grid(ax, 'on');
        xlabel(ax, 'x'); ylabel(ax, 'y'); zlabel(ax, 'z');
        title(ax, 'Difference (radius = absolute error)');
        sgtitle(['Peak-normalized directional energy - ' queryNames{q}]);
    end
end
