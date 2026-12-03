%% 车辆轨迹
function multiObjectTracking(junc, initTime, runFrameNum)

    % 数据路径
    currentPath = fileparts(mfilename('fullpath'));
    dataPath = fullfile(currentPath, junc);
    
    % 添加脚本路径
    folderPath = fullfile(currentPath, 'reID/Utils/misc');
    addpath(folderPath);
    
    % 获取所有 .mat 文件
    matFiles = dir(fullfile(dataPath, "*.mat"));
    
    % 提取文件名，并转换为数值数组用于排序
    fileNames = {matFiles.name};
    numericNames = cellfun(@(x) str2double(x), regexp(fileNames, '\d+', 'match'));
 
    % 对数字进行排序，并获取排序索引
    [~, idx] = sort(numericNames);
 
    % 根据排序索引重新排列 matFiles 结构体数组
    matFiles = matFiles(idx);

    % 拆分字符串提取地图和路口名
    parts = strsplit(junc, '/');
    mapName = parts{1};   
    juncName = parts{2};  
    % 获取当前路口的配置参数
    vehicleparams = getvehicleTrackerConfig(mapName, juncName);
    personparams = getpersonTrackerConfig(mapName, juncName);

    % 路口编号与坐标变换矩阵：出口事件保存为 CARLA 世界坐标，
    % 供 trajectory_prediction 的走廊投影直接使用
    config;
    global dataset;
    townConfigName = mapName;
    if strcmp(mapName, 'Town10HD_Opt')
        townConfigName = 'Town10';   % 数据目录名与 config.m 中的键不同
    end
    juncNum = str2double(regexp(juncName, '\d+', 'match', 'once'));
    juncField = sprintf('intersection_%d', juncNum);
    if isfield(dataset, townConfigName) && ...
            isfield(dataset.(townConfigName), juncField)
        transMatrix = dataset.(townConfigName).(juncField).TransformationMatrix;
    else
        transMatrix = eye(4);
        warning('未找到 %s/%s 的 TransformationMatrix，出口事件保留原始坐标', ...
            townConfigName, juncField);
    end

    % 出口检测范围：从历史数据标定的 effective_ranges.json 读取，
    % 避免用当前数据段的未来轨迹估计 R_eff。
    exitRangeRatio = 0.90;      % 超过 ratio * R_eff 算离开
    vehicleRange = 40.0;        % 历史标定缺失时的默认值
    personRange = 45.0;
    effectiveRangeFile = fullfile(currentPath, 'trajectory_prediction', ...
        'maps', townConfigName, 'effective_ranges.json');
    if isfile(effectiveRangeFile)
        effRanges = jsondecode(fileread(effectiveRangeFile));
        juncKey = sprintf('junc%d', juncNum);
        if isfield(effRanges, juncKey)
            if isfield(effRanges.(juncKey), 'vehicle')
                vehicleRange = effRanges.(juncKey).vehicle;
            end
            if isfield(effRanges.(juncKey), 'person')
                personRange = effRanges.(juncKey).person;
            end
        else
            warning('有效检测范围缺少路口 %d，使用默认值（车辆 %.1f m，行人 %.1f m）', ...
                juncNum, vehicleRange, personRange);
        end
    else
        warning('未找到 %s，使用默认有效检测范围（车辆 %.1f m，行人 %.1f m）', ...
            effectiveRangeFile, vehicleRange, personRange);
    end
     
    vehicletracker = trackerJPDA( ...
        TrackLogic="Integrated", ...
        FilterInitializationFcn=@helperInitLidarCameraFusionFilter, ...
        AssignmentThreshold=vehicleparams.AssignmentThreshold, ...   % 关联阈值
        MaxNumTracks=500, ...
        DetectionProbability=vehicleparams.DetectionProbability, ...      % 检测到目标的概率
        MaxNumEvents=50, ...
        ClutterDensity=vehicleparams.ClutterDensity, ...
        NewTargetDensity=vehicleparams.NewTargetDensity, ...
        ConfirmationThreshold=vehicleparams.ConfirmationThreshold, ...      % 确定为目标的概率
        DeletionThreshold=vehicleparams.DeletionThreshold, ...           % 表示一个跟踪目标被删除所需的最大置信度
        DeathRate=vehicleparams.DeathRate);          

    persontracker = trackerJPDA( ...
        TrackLogic="Integrated", ...
        FilterInitializationFcn=@helperInitLidarCameraFusionFilter, ...
        AssignmentThreshold=personparams.AssignmentThreshold, ...   % 关联阈值
        MaxNumTracks=500, ...
        DetectionProbability=personparams.DetectionProbability, ...      % 检测到目标的概率
        MaxNumEvents=50, ...
        ClutterDensity=personparams.ClutterDensity, ...
        NewTargetDensity=personparams.NewTargetDensity, ...
        ConfirmationThreshold=personparams.ConfirmationThreshold, ...      % 确定为目标的概率
        DeletionThreshold=personparams.DeletionThreshold, ...           % 表示一个跟踪目标被删除所需的最大置信度
        DeathRate=personparams.DeathRate);
                          
    % 定义轨迹点的数量
    numFrames = runFrameNum;
    % 设置固定的初始位置 
    initialPosition = [0, 0, 0.98]; 
    
    % 重复初始位置构成轨迹点
    waypoints = repmat(initialPosition, numFrames, 1);
    
    % 设置每个点的到达时间，模拟静止车辆的时间流逝
    initialTime = initTime;
    timeInterval = 0.05;   % 每点的时间间隔
    timeOfArrival = initialTime + (0:numFrames-1)' * timeInterval;
    
    % 设置静止车辆的速度为零
    velocities = zeros(numFrames, 3);
    
    % 创建 `waypointTrajectory` 对象
    egoTrajectory = waypointTrajectory(waypoints, ...
        TimeOfArrival=timeOfArrival, ...
        Velocities=velocities, ...
        ReferenceFrame="ENU");
    
    % 初始化上一帧的时间变量
    prevTime = -inf;
    % 初始化一个结构体数组来保存每个目标的轨迹
    vehicleTracks = struct('TrackID', {}, 'Positions', {}, 'Velocities', {}, 'Timestamps', {}, 'Features', {}, 'Categories', {});
    personTracks = struct('TrackID', {}, 'Positions', {}, 'Velocities', {}, 'Timestamps', {}, 'Features', {}, 'Categories', {});
    vehicleevaluationTracks =  struct('Time', {}, 'TrackID', {}, 'Position', {});
    personevaluationTracks =  struct('Time', {}, 'TrackID', {}, 'Position', {});
    % detectionsBool = false;

    % 开始逐帧处理
    for frame = 1:numFrames
        % 加载当前帧数据
        fileName = fullfile(dataPath, matFiles(frame).name);
        disp(['正在处理文件: ', fileName]);
        load(fileName, 'datalog');
        
        % 确保 LidarData.Pose.XXX 是 double 类型
        datalog.LidarData.Pose.Orientation = double(datalog.LidarData.Pose.Orientation);
        datalog.LidarData.Pose.Velocity = double(datalog.LidarData.Pose.Velocity);
        datalog.LidarData.Pose.Position = double(datalog.LidarData.Pose.Position);
        
        % 获取时间戳
        time = double(datalog.LidarData.Timestamp);
        if time <= prevTime
            warning('时间戳未递增，跳过帧 %d: 当前时间戳 %f', frame, time);
            continue;
        end
        % 更新上一帧时间
        prevTime = time;
        
        % 获取 ego 车辆的位置信息
        [pos, orient, vel] = egoTrajectory.lookupPose(egoTrajectory.TimeOfArrival(1));
        egoPose.Position = pos;
        egoPose.Orientation = eulerd(orient, "ZYX", "frame");
        egoPose.Velocity = vel;
    
        % 提取雷达检测数据
        [lidarBoxes, lidarPose] = helperExtractLidarData(datalog);
        % 转成 double
        lidarBoxes = double(lidarBoxes);
        if isempty(lidarBoxes) || size(lidarBoxes, 2) < 9
            lidarBoxes = zeros(0, 9);
        end
        lidarDetections = helperAssembleLidarDetections(lidarBoxes, lidarPose, time, 1, egoPose);

        vehiclelidarDetections = cell(0, 1);
        personlidarDetections = cell(0, 1);
        for i = 1:numel(lidarDetections)
            % 保证基础属性不缺失
            attr = lidarDetections{i}.ObjectAttributes;
            if ~isfield(attr, 'Feature')
                attr.Feature = [];
            end
            if ~isfield(attr, 'Category')
                attr.Category = "Unknown";
            end
            lidarDetections{i}.ObjectAttributes = attr;
            
            % 如果 Measurement 的第 1 列第 5 行（即第 5 个元素）值 > 1 为 vehicle，否则为 person
            if lidarDetections{i}.Measurement(5) > 1
                vehiclelidarDetections = [vehiclelidarDetections; lidarDetections(i)];
            else
                personlidarDetections = [personlidarDetections; lidarDetections(i)];
            end
        end
            
        % 提取相机检测数据
        cameraDetections = cell(0, 1);
        for k = 1:numel(datalog.CameraData)
            [camBBox, cameraPose] = helperExtractCameraData(datalog, dataPath, k);
            camBBox = double(camBBox);
            if isempty(camBBox) || size(camBBox, 2) < 4
                camBBox = zeros(0, 4);
            end
            if isfield(datalog.CameraData(k), 'Features')
                currentFeatures = double(datalog.CameraData(k).Features); 
            else
                currentFeatures = []; % 如果这帧没有特征，传空
            end
            currentCategory = datalog.CameraData(k).Category;
            thisCameraDetections = helperAssembleCameraDetections(camBBox, cameraPose, time, k + 1, egoPose, currentFeatures, currentCategory);
            cameraDetections = [cameraDetections; thisCameraDetections]; 
        end

        vehiclecameraDetections = cell(0, 1);
        personcameraDetections = cell(0, 1);

        for i = 1:numel(cameraDetections)
            % 保证基础属性不缺失
            attr = cameraDetections{i}.ObjectAttributes;
            if ~isfield(attr, 'Feature')
                attr.Feature = [];
            end
            if ~isfield(attr, 'Category')
                attr.Category = "Unknown";
            end
            cameraDetections{i}.ObjectAttributes = attr;
            
            % 按类别分流
            if strcmp(attr.Category, 'vehicle')
                vehiclecameraDetections = [vehiclecameraDetections; cameraDetections(i)];
            elseif strcmp(attr.Category, 'person')
                personcameraDetections = [personcameraDetections; cameraDetections(i)];
            end
        end
       
        % 合并检测结果
        if frame == 1
            vehicleDetections = vehiclelidarDetections;
            pedestrianDetections = personlidarDetections;
        else
            vehicleDetections = [vehiclelidarDetections; vehiclecameraDetections];
            pedestrianDetections = [personlidarDetections; personcameraDetections];
        end
        % if frame == 1
        %     detections = lidarDetections;
        % else
        %     detections = [lidarDetections; cameraDetections];
        % end
        % 
        % if ~isempty(detections)
        %    detectionsBool = true;
        % end 
        % 
        % if ~detectionsBool
        %    continue;
        % end

        % 确保ObjectAttributes都包含 Feature 和 Category 字段
        % for i = 1:numel(vehicleDetections)
        %     attr = vehicleDetections{i}.ObjectAttributes;
        %     if ~isfield(attr, 'Feature')
        %         attr.Feature = [];
        %     end
        %     if ~isfield(attr, 'Category')
        %         attr.Category = "Unknown";
        %     end
        %     vehicleDetections{i}.ObjectAttributes = attr;
        % end
        % for i = 1:numel(pedestrianDetections)
        %     attr = pedestrianDetections{i}.ObjectAttributes;
        %     if ~isfield(attr, 'Feature')
        %         attr.Feature = [];
        %     end
        %     if ~isfield(attr, 'Category')
        %         attr.Category = "Unknown";
        %     end
        %     pedestrianDetections{i}.ObjectAttributes = attr;
        % end

        % 送入跟踪器目标
        % [tracks] = tracker(detections, time);
        [vehicletracks] = vehicletracker(vehicleDetections, time);
        [persontracks] = persontracker(pedestrianDetections, time);
        % tracks = [vehicletracks; persontracks];

        % 将相机检测按相机索引分组
        vehiclecamDetCell = cell(6, 1);
        for d = 1:numel(vehiclecameraDetections)
            camIdx = vehiclecameraDetections{d}.MeasurementParameters.CameraIndex;
            if camIdx >= 1 && camIdx <= 6
                vehiclecamDetCell{camIdx}{end+1} = vehiclecameraDetections{d};
            end
        end

        personcamDetCell = cell(6, 1);
        for d = 1:numel(personcameraDetections)
            camIdx = personcameraDetections{d}.MeasurementParameters.CameraIndex;
            if camIdx >= 1 && camIdx <= 6
                personcamDetCell{camIdx}{end+1} = personcameraDetections{d};
            end
        end

        % 遍历每条轨迹，用中心距离最近匹配提取特征
        for t = 1:length(vehicletracks)
            trackID = vehicletracks(t).TrackID;
            position = vehicletracks(t).State([1, 3, 6]);
            velocity = vehicletracks(t).State([2, 4, 7]);
            dim_track = vehicletracks(t).State([9,10,11]);
            yaw_track = vehicletracks(t).State(8);

            [position, velocity, dim_track, yaw_track] = transformForward(position, velocity, dim_track, yaw_track, egoPose);

            featureVec = [];       % 最终特征
            categoryVal = "Unknown";
            globalMinDist = inf;   % 全局最小距离
            % vehiclebestDetection = [];
            clear vehiclebestDetection;

            % 遍历所有相机
            for camIdx = 1:numel(datalog.CameraData)
                cameraPose = datalog.CameraData(camIdx).Pose;
                camera = getMonoCamera(camIdx, cameraPose);

                % 投影3D框
                [projCuboid, isValid] = cuboidProjection(camera, position, dim_track, yaw_track);
                if ~isValid
                    continue;
                end
                u = projCuboid(:,1);  v = projCuboid(:,2);
                if any(isnan(u)) || any(isnan(v))
                    continue;
                end
                projBox = [min(u), min(v), max(u)-min(u), max(v)-min(v)];
                center_proj = [projBox(1)+projBox(3)/2, projBox(2)+projBox(4)/2];

                % 该相机下的检测
                dets = vehiclecamDetCell{camIdx};
                if isempty(dets)
                    continue;
                end

                % 寻找该相机下距离最小的检测
                for d = 1:numel(dets)
                    meas = dets{d}.Measurement;
                    detBox = meas(1:4)';
                    center_det = [detBox(1)+detBox(3)/2, detBox(2)+detBox(4)/2];
                    dist = norm(center_proj - center_det);
                    if dist < globalMinDist
                        globalMinDist = dist;
                        % 记录这个检测
                        vehiclebestDetection = dets{d};
                    end
                end
            end

            % 使用全局距离最小的那个检测提取特征
            if exist('vehiclebestDetection', 'var')
                %提取特征
                if isfield(vehiclebestDetection.ObjectAttributes, 'Feature') && ...
                   ~isempty(vehiclebestDetection.ObjectAttributes.Feature)
                    featureVec = vehiclebestDetection.ObjectAttributes.Feature;
                end
                % 提取类别
                if isfield(vehiclebestDetection.ObjectAttributes, 'Category') && ...
                   ~isempty(vehiclebestDetection.ObjectAttributes.Category)
                    categoryVal = string(vehiclebestDetection.ObjectAttributes.Category);
                end
            else
                trackIdx = find([vehicleTracks.TrackID] == trackID);
                if ~isempty(trackIdx)
                    prevFeatures = vehicleTracks(trackIdx).Features;
                    if ~isempty(prevFeatures)
                        featureVec = prevFeatures(end, :);
                    end
                    prevCats = vehicleTracks(trackIdx).Categories;
                    if ~isempty(prevCats)
                        categoryVal = string(prevCats(end));
                    end
                end
            end

            % 转成行向量
            if ~isempty(featureVec) && size(featureVec, 1) > 1
                featureVec = featureVec';
            end

            % 更新allTracks
            trackIdx = find([vehicleTracks.TrackID] == trackID);
            if isempty(trackIdx)
                vehicleTracks(end+1) = struct('TrackID', trackID, ...
                                          'Positions', position', ...
                                          'Velocities', velocity', ...
                                          'Timestamps', time, ...
                                          'Features', featureVec, ...
                                          'Categories', categoryVal);
            else
                vehicleTracks(trackIdx).Positions = [vehicleTracks(trackIdx).Positions; position'];
                vehicleTracks(trackIdx).Velocities = [vehicleTracks(trackIdx).Velocities; velocity'];
                vehicleTracks(trackIdx).Timestamps = [vehicleTracks(trackIdx).Timestamps; time];

                if ~isempty(featureVec)
                    vehicleTracks(trackIdx).Features = [vehicleTracks(trackIdx).Features; featureVec];
                    if ~exist('featureDim', 'var')
                        featureDim = length(featureVec);
                    end
                else
                    if exist('featureDim', 'var')
                        vehicleTracks(trackIdx).Features = [vehicleTracks(trackIdx).Features; nan(1, featureDim)];
                    end
                end

                vehicleTracks(trackIdx).Categories = [vehicleTracks(trackIdx).Categories; categoryVal];
            end
        end

        for t = 1:length(vehicletracks)
            trackID = vehicletracks(t).TrackID;
            position = vehicletracks(t).State([1, 3, 6]);
            vehicleevaluationTracks(end+1).Time = time;
            vehicleevaluationTracks(end).TrackID = trackID;
            vehicleevaluationTracks(end).Position = position;
        end

        for t = 1:length(persontracks)
            trackID = persontracks(t).TrackID;
            position = persontracks(t).State([1, 3, 6]);
            velocity = persontracks(t).State([2, 4, 7]);
            dim_track = persontracks(t).State([9,10,11]);
            yaw_track = persontracks(t).State(8);

            [position, velocity, dim_track, yaw_track] = transformForward(position, velocity, dim_track, yaw_track, egoPose);

            featureVec = [];       % 最终特征
            categoryVal = "Unknown";
            globalMinDist = inf;   % 全局最小距离
            % personbestDetection = [];
            clear personbestDetection;

            % 遍历所有相机
            for camIdx = 1:numel(datalog.CameraData)
                cameraPose = datalog.CameraData(camIdx).Pose;
                camera = getMonoCamera(camIdx, cameraPose);

                % 投影3D框
                [projCuboid, isValid] = cuboidProjection(camera, position, dim_track, yaw_track);
                if ~isValid
                    continue;
                end
                u = projCuboid(:,1);  v = projCuboid(:,2);
                if any(isnan(u)) || any(isnan(v))
                    continue;
                end
                projBox = [min(u), min(v), max(u)-min(u), max(v)-min(v)];
                center_proj = [projBox(1)+projBox(3)/2, projBox(2)+projBox(4)/2];

                % 该相机下的检测
                dets = personcamDetCell{camIdx};
                if isempty(dets)
                    continue;
                end

                % 寻找该相机下距离最小的检测
                for d = 1:numel(dets)
                    meas = dets{d}.Measurement;
                    detBox = meas(1:4)';
                    center_det = [detBox(1)+detBox(3)/2, detBox(2)+detBox(4)/2];
                    dist = norm(center_proj - center_det);
                    if dist < globalMinDist
                        globalMinDist = dist;
                        % 记录这个检测
                        personbestDetection = dets{d};
                    end
                end
            end

            % 使用全局距离最小的那个检测提取特征
            if exist('personbestDetection', 'var')
                %提取特征
                if isfield(personbestDetection.ObjectAttributes, 'Feature') && ...
                   ~isempty(personbestDetection.ObjectAttributes.Feature)
                    featureVec = personbestDetection.ObjectAttributes.Feature;
                end
                % 提取类别
                if isfield(personbestDetection.ObjectAttributes, 'Category') && ...
                   ~isempty(personbestDetection.ObjectAttributes.Category)
                    categoryVal = string(personbestDetection.ObjectAttributes.Category);
                end
            else
                trackIdx = find([personTracks.TrackID] == trackID);
                if ~isempty(trackIdx)
                    prevFeatures = personTracks(trackIdx).Features;
                    if ~isempty(prevFeatures)
                        featureVec = prevFeatures(end, :);
                    end
                    prevCats = personTracks(trackIdx).Categories;
                    if ~isempty(prevCats)
                        categoryVal = string(prevCats(end));
                    end
                end
            end

            % 转成行向量
            if ~isempty(featureVec) && size(featureVec, 1) > 1
                featureVec = featureVec';
            end

            % 更新allTracks
            trackIdx = find([personTracks.TrackID] == trackID);
            if isempty(trackIdx)
                personTracks(end+1) = struct('TrackID', trackID, ...
                                          'Positions', position', ...
                                          'Velocities', velocity', ...
                                          'Timestamps', time, ...
                                          'Features', featureVec, ...
                                          'Categories', categoryVal);
            else
                personTracks(trackIdx).Positions = [personTracks(trackIdx).Positions; position'];
                personTracks(trackIdx).Velocities = [personTracks(trackIdx).Velocities; velocity'];
                personTracks(trackIdx).Timestamps = [personTracks(trackIdx).Timestamps; time];

                if ~isempty(featureVec)
                    personTracks(trackIdx).Features = [personTracks(trackIdx).Features; featureVec];
                    if ~exist('featureDim', 'var')
                        featureDim = length(featureVec);
                    end
                else
                    if exist('featureDim', 'var')
                        personTracks(trackIdx).Features = [personTracks(trackIdx).Features; nan(1, featureDim)];
                    end
                end

                personTracks(trackIdx).Categories = [personTracks(trackIdx).Categories; categoryVal];
            end
        end

        for t = 1:length(persontracks)
            trackID = persontracks(t).TrackID;
            position = persontracks(t).State([1, 3, 6]);
            personevaluationTracks(end+1).Time = time;
            personevaluationTracks(end).TrackID = trackID;
            personevaluationTracks(end).Position = position;
        end
    
    end


    %% 后处理：为每条轨迹生成单一的代表特征
    % 只取轨迹末端最近 featureWindowFrames 帧（20 Hz 下 30 帧 = 1.5 s）。
    % 这样代表特征只依赖轨迹结束前的观测，符合伪在线原则；整条轨迹的
    % 中位数会把很早期的外观也算进来，且在线使用时无法获得。
    featureWindowFrames = 30;
    for t = 1:numel(vehicleTracks)
        catVals = string(vehicleTracks(t).Categories);
        validCat = catVals(catVals ~= "Unknown");
        if isempty(validCat)
            representativeCat = "vehicle";
        else
            representativeCat = string(mode(categorical(validCat)));
        end
        vehicleTracks(t).Categories = representativeCat;   % 覆盖为标量

        featMat = vehicleTracks(t).Features;
        if isempty(featMat)
            vehicleTracks(t).RepresentativeFeature = [];
            continue;
        end
        k = min(size(featMat, 1), featureWindowFrames);
        recentFeats = featMat(end-k+1:end, :);
        validRows = ~all(isnan(recentFeats), 2);
        if sum(validRows) == 0
            vehicleTracks(t).RepresentativeFeature = [];
            continue;
        end
        vehicleTracks(t).RepresentativeFeature = ...
            median(recentFeats(validRows, :), 1, 'omitnan');
    end
    for t = 1:numel(personTracks)
        catVals = string(personTracks(t).Categories);
        validCat = catVals(catVals ~= "Unknown");
        if isempty(validCat)
            representativeCat = "person";
        else
            representativeCat = string(mode(categorical(validCat)));
        end
        personTracks(t).Categories = representativeCat;   % 覆盖为标量

        featMat = personTracks(t).Features;
        if isempty(featMat)
            personTracks(t).RepresentativeFeature = [];
            continue;
        end
        k = min(size(featMat, 1), featureWindowFrames);
        recentFeats = featMat(end-k+1:end, :);
        validRows = ~all(isnan(recentFeats), 2);
        if sum(validRows) == 0
            personTracks(t).RepresentativeFeature = [];
            continue;
        end
        personTracks(t).RepresentativeFeature = ...
            median(recentFeats(validRows, :), 1, 'omitnan');
    end
    
    %% 保存全部轨迹，用做计算指标
    % 轨迹文件夹
    dirParts = strsplit(junc, '/');
    allTracksFolderPath = fullfile(currentPath, 'Evaluation', dirParts{1});
    if ~exist(allTracksFolderPath, 'dir')
        mkdir(allTracksFolderPath);
    end

    % 保存车辆 evaluation 轨迹
    vehicleEvalFile = [dirParts{2}, '_vehicle_trackedTracks.mat'];
    vehicleEvalPath = fullfile(allTracksFolderPath, vehicleEvalFile);
    save(vehicleEvalPath, 'vehicleevaluationTracks');

    % 保存行人 evaluation 轨迹
    personEvalFile = [dirParts{2}, '_person_trackedTracks.mat'];
    personEvalPath = fullfile(allTracksFolderPath, personEvalFile);
    save(personEvalPath, 'personevaluationTracks');
    
    %% 保存全部轨迹
    % 不做长度过滤：用整条轨迹长度筛选属于离线预处理，
    % 可能把真实的短出口轨迹漏掉。是否可用交给下游按时间/质量判断。

    % ===== 出口事件：最后位置到达有效检测范围边界 =====
    vehicleExitEvents = buildExitEvents(vehicleTracks, vehicleRange, exitRangeRatio, ...
        transMatrix, juncNum, "vehicle");
    personExitEvents = buildExitEvents(personTracks, personRange, exitRangeRatio, ...
        transMatrix, juncNum, "person");
    disp([' 有效检测范围: 车辆 ', num2str(vehicleRange, '%.1f'), ...
          ' m, 行人 ', num2str(personRange, '%.1f'), ' m']);

    % 轨迹目录
    tracksDirectory = fullfile(dataPath, "tracks");
    if ~exist(tracksDirectory, 'dir')
        mkdir(tracksDirectory);
    end
    % 保存全部车辆轨迹
    vehicleTrackPath = fullfile(tracksDirectory, 'trackedVehicleData.mat');
    save(vehicleTrackPath, 'vehicleTracks');
    % 保存全部行人轨迹
    personTrackPath = fullfile(tracksDirectory, 'trackedPersonData.mat');
    save(personTrackPath, 'personTracks');

    % 保存离开路口的出口事件（trajectory_prediction 的输入）
    exitEventPath = fullfile(tracksDirectory, 'exitEvents.mat');
    save(exitEventPath, 'vehicleExitEvents', 'personExitEvents');
    disp([' 轨迹提取完毕！数据已保存到 ', tracksDirectory]);
    disp([' 出口事件已保存到 ', exitEventPath]);

end


function [projectedCuboids, isValid] = cuboidProjection(camera, pos, dim, yaw)
    numCuboids = size(pos, 2);
    projectedCuboids = zeros(8, 2, numCuboids);
    isValid = true(1, numCuboids);
    
    % 计算相机的FOV
    [azFov, elFov] = computeFieldOfView(camera.Intrinsics.FocalLength, camera.Intrinsics.ImageSize);
    
    % 预计算相机位姿
    R = rotmat(quaternion([camera.Yaw camera.Pitch camera.Roll], 'eulerd', 'ZYX', 'frame'), 'frame');
    p = [camera.SensorLocation camera.Height];
    tform = rigid3d(R', p);
    
    for i = 1:numCuboids
        projection = singleProjection(camera, pos(:,i), dim(:,i), yaw(i), tform, azFov, elFov);
        projectedCuboids(:,:,i) = projection;
        if any(isnan(projection(:)))
            isValid(i) = false;
        end
    end
end

function projectedCuboid = singleProjection(camera, pos, dim, yaw, tform, azFov, elFov)
    % 定义标准顶点
    v = [ 0.5   -0.5    0.5;
          0.5    0.5    0.5;
         -0.5    0.5    0.5;
         -0.5   -0.5    0.5;
          0.5   -0.5   -0.5;
          0.5    0.5   -0.5;
         -0.5    0.5   -0.5;
         -0.5   -0.5   -0.5];
    v = v([4 1 2 3 8 5 6 7], :);
    
    % 缩放
    v = v .* dim(:)';
    
    % 旋转
    orient = quaternion([yaw 0 0], 'eulerd', 'ZYX', 'frame');
    v = rotatepoint(orient, v);
    
    % 平移
    vWorld = v + pos(:)';
    
    % 坐标系转换,从车辆坐标系转换到相机坐标系
    vCamera = transformPointsInverse(tform, vWorld);
    
    % 计算视角并判断是否在视野内
    [az, el] = cart2sph(vCamera(:,1), vCamera(:,2), vCamera(:,3));
    inside = abs(az) < azFov/2 & abs(el) < elFov/2;
    
    % 只要有 >=1 个点在视野内，且物体在相机前方
    % 避免边缘截断时整个框消失
    if sum(inside) >= 1 && any(vCamera(:,1) > 0)
        projectedCuboid = vehicleToImage(camera, vWorld + [0 0 0.3158]); 
    else
        projectedCuboid = nan(8, 2);
    end
end

function [azFov, elFov] = computeFieldOfView(focalLength, imageSize)
    azFov = 2 * atan(imageSize(2) / (2 * focalLength(1)));
    elFov = 2 * atan(imageSize(1) / (2 * focalLength(2)));
end

function acc = estimateAcceleration(positions, timestamps)
    % 用最后 5 个点做二次最小二乘，估计出口时刻的加速度。
    % 控制器（CT-EKF）状态里没有加速度，有限差分比单帧差分稳。
    k = min(size(positions, 1), 5);
    if k < 3
        acc = zeros(1, 3);
        return;
    end
    t = timestamps(end-k+1:end) - timestamps(end-k+1);
    p = positions(end-k+1:end, :);
    A = [ones(k, 1), t, 0.5 * t.^2];
    coeff = A \ p;
    acc = coeff(3, :)';
    acc = acc(:)';
end

function events = buildExitEvents(tracks, effectiveRange, rangeRatio, ...
        transMatrix, juncNum, defaultCategory)
    % 最后位置超过 ratio * R_eff，认为目标已离开雷达有效检测范围。
    events = struct('TrackID', {}, 'ExitTime', {}, 'Position', {}, ...
        'Velocity', {}, 'Acceleration', {}, 'Feature', {}, 'Category', {}, ...
        'Junction', {}, 'DistanceFromJunction', {}, 'EffectiveRange', {});
    if isempty(tracks) || isempty(effectiveRange) || ~isfinite(effectiveRange)
        return;
    end
    threshold = rangeRatio * effectiveRange;

    for t = 1:numel(tracks)
        positions = tracks(t).Positions;
        timestamps = tracks(t).Timestamps;
        if size(positions, 1) < 2
            continue;
        end
        distFromJunction = norm(positions(end, 1:2));
        if distFromJunction < threshold
            continue;
        end

        kEnd = max(1, size(positions, 1) - 4);
        dtEnd = timestamps(end) - timestamps(kEnd);
        if dtEnd > 0
            vel = (positions(end, :) - positions(kEnd, :)) / dtEnd;
        else
            vel = zeros(1, 3);
        end
        acc = estimateAcceleration(positions, timestamps);

        feat = [];
        if isfield(tracks(t), 'RepresentativeFeature') && ...
                ~isempty(tracks(t).RepresentativeFeature)
            feat = tracks(t).RepresentativeFeature;
        elseif isfield(tracks(t), 'Features') && ~isempty(tracks(t).Features)
            featMat = tracks(t).Features;
            valid = ~all(isnan(featMat), 2);
            if any(valid)
                feat = median(featMat(valid, :), 1, 'omitnan');
            end
        end
        if isfield(tracks(t), 'Categories') && ~isempty(tracks(t).Categories)
            cat = string(tracks(t).Categories);
            cat = cat(1);
        else
            cat = defaultCategory;
        end

        % 雷达坐标 -> CARLA 世界坐标
        posWorld = (transMatrix * [positions(end, :)'; 1])';
        velWorld = (transMatrix(1:3, 1:3) * vel')';
        accWorld = (transMatrix(1:3, 1:3) * acc')';

        events(end+1) = struct( ...
            'TrackID', tracks(t).TrackID, ...
            'ExitTime', timestamps(end), ...
            'Position', posWorld(1:3), ...
            'Velocity', velWorld(1:3), ...
            'Acceleration', accWorld(1:3), ...
            'Feature', feat, ...
            'Category', cat, ...
            'Junction', juncNum, ...
            'DistanceFromJunction', distFromJunction, ...
            'EffectiveRange', effectiveRange);
    end
end
