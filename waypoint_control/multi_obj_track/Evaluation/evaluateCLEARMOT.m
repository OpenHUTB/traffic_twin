function metricTable = evaluateCLEARMOT(tracks, truths, varargin)
%evaluateCLEARMOT 在真值与跟踪时间戳并集上计算 CLEAR MOT 指标。
%
%   与 MATLAB trackCLEARMetrics 的区别：
%   - 时间步取真值时间与跟踪时间的并集，不要求跟踪时间是真值的子集；
%   - 某时刻只有跟踪没有真值时，跟踪目标计为虚检（FP）；
%   - 某时刻只有真值没有跟踪时，真值目标计为漏检（FN）；
%   - 跟踪轨迹超出真值最后出现时刻的部分不做截断，同样计为虚检。
%
%   输入：
%     tracks - 结构体数组，字段 Time、TrackID、Position
%     truths - 结构体数组，字段 Time、TruthID、Position
%   可选参数：
%     DistanceScale   - 欧氏距离尺度，默认 2 m
%     SimilarityThreshold - 相似度阈值，默认 0.5
%
%   输出：
%     metricTable - 表，含 MOTA(%)、MOTP(%)、IDSW、FN、FP、TP

    parser = inputParser;
    addParameter(parser, 'DistanceScale', 2, @(x) isscalar(x) && x > 0);
    addParameter(parser, 'SimilarityThreshold', 0.5, ...
        @(x) isscalar(x) && x >= 0 && x <= 1);
    parse(parser, varargin{:});
    scale = parser.Results.DistanceScale;
    simThreshold = parser.Results.SimilarityThreshold;

    tracks = tracks(:);
    truths = truths(:);

    if isempty(truths)
        metricTable = table(0, 0, 0, 0, 0, 0, ...
            'VariableNames', ...
            {'MOTA (%)', 'MOTP (%)', 'ID Switches', ...
             'False Negative', 'False Positive', 'True Positive'});
        return;
    end
    if isempty(tracks)
        totalGT = numel(truths);
        metricTable = table(0, 0, 0, totalGT, 0, 0, ...
            'VariableNames', ...
            {'MOTA (%)', 'MOTP (%)', 'ID Switches', ...
             'False Negative', 'False Positive', 'True Positive'});
        return;
    end

    truthTimes = [truths.Time];
    trackTimes = [tracks.Time];
    timesteps = unique([truthTimes, trackTimes]);

    TP = 0;
    FP = 0;
    FN = 0;
    IDSW = 0;
    similaritySum = 0;
    totalGT = 0;
    previousMatches = zeros(0, 2);   % [TrackID, TruthID]

    for t = 1:numel(timesteps)
        tt = timesteps(t);
        truthIdx = find(truthTimes == tt);
        trackIdx = find(trackTimes == tt);
        numTruths = numel(truthIdx);
        numTracks = numel(trackIdx);

        totalGT = totalGT + numTruths;

        if numTruths == 0
            % 只有跟踪，没有真值：全部计为虚检
            FP = FP + numTracks;
            continue;
        end
        if numTracks == 0
            % 只有真值，没有跟踪：全部计为漏检
            FN = FN + numTruths;
            continue;
        end

        % 相似度矩阵：真值 x 跟踪
        S = zeros(numTruths, numTracks);
        for i = 1:numTruths
            pTruth = reshape(truths(truthIdx(i)).Position, 1, []);
            for j = 1:numTracks
                pTrack = reshape(tracks(trackIdx(j)).Position, 1, []);
                nxy = min(2, min(numel(pTruth), numel(pTrack)));
                d = norm(pTruth(1:nxy) - pTrack(1:nxy));
                S(i, j) = max(0, 1 - d / scale);
            end
        end

        % 保持上一帧的匹配对：与 MATLAB trackCLEARMetrics 一致，
        % 先给上一帧匹配对加大奖励，再按相似度阈值截断
        score = S;
        if ~isempty(previousMatches)
            truthIDs = [truths(truthIdx).TruthID];
            trackIDs = [tracks(trackIdx).TrackID];
            for m = 1:size(previousMatches, 1)
                prevTrack = previousMatches(m, 1);
                prevTruth = previousMatches(m, 2);
                pi = find(trackIDs == prevTrack, 1);
                gi = find(truthIDs == prevTruth, 1);
                if ~isempty(pi) && ~isempty(gi)
                    score(gi, pi) = score(gi, pi) + realmax;
                end
            end
        end
        score(S < simThreshold) = 0;

        matching = matchpairs(score, 0, 'max');
        numMatches = size(matching, 1);

        TP = TP + numMatches;
        FN = FN + numTruths - numMatches;
        FP = FP + numTracks - numMatches;

        truthIDs = [truths(truthIdx).TruthID];
        trackIDs = [tracks(trackIdx).TrackID];
        currentMatches = zeros(numMatches, 2);
        for m = 1:numMatches
            gi = matching(m, 1);
            pi = matching(m, 2);
            currentMatches(m, :) = [trackIDs(pi), truthIDs(gi)];
            similaritySum = similaritySum + S(gi, pi);
        end

        % ID 切换：上一帧某个真值匹配的跟踪 ID 与当前帧不同
        for m = 1:size(previousMatches, 1)
            prevTrack = previousMatches(m, 1);
            prevTruth = previousMatches(m, 2);
            currentTruth = currentMatches(:, 2) == prevTruth;
            if any(currentTruth) && ...
                    currentMatches(find(currentTruth, 1), 1) ~= prevTrack
                IDSW = IDSW + 1;
            end
        end
        previousMatches = currentMatches;
    end

    if totalGT == 0
        MOTA = 0;
    else
        MOTA = 1 - (FN + FP + IDSW) / totalGT;
    end
    if TP == 0
        MOTP = 0;
    else
        MOTP = similaritySum / TP;
    end

    metricTable = table(100 * MOTA, 100 * MOTP, IDSW, FN, FP, TP, ...
        'VariableNames', ...
        {'MOTA (%)', 'MOTP (%)', 'ID Switches', ...
         'False Negative', 'False Positive', 'True Positive'});
end
