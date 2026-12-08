clc;
clearvars;
close all;

% File name definition
file_sources = '/Users/filippo/Documents/PoliMi/Altro/Dataset Tesi/arvedi_auditorium_dataset/pos_sources.csv';
file_receivers = '/Users/filippo/Documents/PoliMi/Altro/Dataset Tesi/arvedi_auditorium_dataset/pos_receivers.csv';

% CSV reading (with ';' specified as delimiter)
sources = readtable(file_sources, 'Delimiter', ';');
receivers = readtable(file_receivers, 'Delimiter', ';');

% Coordinates extraction for sources and receivers
src_x = sources.x;
src_y = sources.y;
src_z = sources.z;
src_labels = sources.source; 

% Extract the central coordinates and labels of the receivers
rec_x = receivers.C_x;
rec_y = receivers.C_y;
rec_z = receivers.C_z;
rec_labels = receivers.mic; % Column 'mic' for the names of the receivers

% Define the selected positions (receiver names) to highlight
selected_pos = {'A413', 'A302', 'A505', 'A102', 'A109', 'A207'}; 

% Matching the selected positions with the receiver labels
idx_selected = ismember(string(rec_labels), selected_pos);
idx_others = ~idx_selected; % Tutti gli altri ricevitori

% 3D Map
figure('Name', 'Mappa Sorgenti e Ricevitori', 'NumberTitle', 'off');
hold on;
grid on;

% 1. In blue, the receivers that are NOT selected
scatter3(rec_x(idx_others), rec_y(idx_others), rec_z(idx_others), ...
    50, 'b', 'filled', 'DisplayName', 'Ricevitori');

% 2. In yellow, the selected receivers
scatter3(rec_x(idx_selected), rec_y(idx_selected), rec_z(idx_selected), ...
    80, 'y', 'filled', 'MarkerEdgeColor', 'k', 'DisplayName', 'Ricevitori Selezionati');

% Name of the receivers
% find(idx_selected) returns the indices (the rows)
idx_list = find(idx_selected)';
for i = idx_list
    text(rec_x(i), rec_y(i), rec_z(i) + 0.08, char(rec_labels(i)), ...
        'FontSize', 11, 'Color', 'k', 'FontWeight', 'bold', ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom');
end

% 3. Red traingles (sources)
scatter3(src_x, src_y, src_z, 100, 'r', '^', 'filled', 'DisplayName', 'Sorgenti');

% Name of the source
for i = 1:height(sources)
    text(src_x(i), src_y(i), src_z(i) + 0.08, char(src_labels(i)), ...
        'FontSize', 10, 'Color', 'r', 'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom');
end

% Settings for the aesthetic appearance of the plot
xlabel('X axis [m]');
ylabel('Y axis [m]');
zlabel('Z axis [m]');
title('3D map with selected positions highlighted');
legend('Location', 'best');
view(3); % Imposta la vista 3D
axis equal; % Proporzioni reali
hold off;