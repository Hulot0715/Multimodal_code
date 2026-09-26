function step8_run_covarep(covarep_root, input_dir, sample_period_seconds)
%STEP8_RUN_COVAREP 调用官方 COVAREP 批量提取 WAV 帧级声学特征。

if ~isfolder(covarep_root)
    error('COVAREP root does not exist: %s', covarep_root);
end
if ~isfolder(input_dir)
    error('Input directory does not exist: %s', input_dir);
end

extractor = fullfile(covarep_root, 'feature_extraction', ...
    'COVAREP_feature_extraction.m');
if ~isfile(extractor)
    error('COVAREP_feature_extraction.m was not found: %s', extractor);
end

% 将COVAREP追加到搜索路径末尾，避免其中面向旧版MATLAB的同名函数
% （例如内部调用wavread的audioread.m）覆盖当前MATLAB自带函数。
addpath(genpath(covarep_root), '-end');

audio_reader = which('audioread');
if isempty(audio_reader)
    error('MATLAB audioread is unavailable.');
end

fprintf('COVAREP input directory: %s\n', input_dir);
fprintf('Feature sampling period: %.6f seconds\n', sample_period_seconds);
fprintf('Audio reader: %s\n', audio_reader);
COVAREP_feature_extraction(input_dir, sample_period_seconds);
fprintf('COVAREP batch extraction finished.\n');
end
