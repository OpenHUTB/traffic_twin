function params = getvehicleTrackerConfig(mapName, juncName)
    % 定义所有路口的跟踪器的超参数

    switch mapName
        case 'Town01'
            switch juncName
                case 'test_data_junc1'
                    params.AssignmentThreshold   = [10.5931980769760 20.6109007224522];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.746037350223033;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 1.98707373973405e-08;
                    params.NewTargetDensity      = 1.38935371142489e-07;
                    params.ConfirmationThreshold = 0.988596149418680;
                    params.DeletionThreshold     = 0.551207894776409;
                    params.DeathRate             = 0.564283920861690;
            
                case 'test_data_junc2'
                    % 为路口2设置不同的参数
                    params.AssignmentThreshold   = [11.4964922403104 24.7043186375859];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.893460614566182;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 9.95052015370506e-07;
                    params.NewTargetDensity      = 6.31489337354542e-06;
                    params.ConfirmationThreshold = 0.983604870623160;
                    params.DeletionThreshold     = 0.516303809270453;
                    params.DeathRate             = 0.324570732835291;
            
                case 'test_data_junc3'
                    % 为路口3设置不同的参数
                    params.AssignmentThreshold   = [3.41774326286932 29.9718149294276];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.831434037698859;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 9.98759128985741e-07;
                    params.NewTargetDensity      = 1.92305080215396e-06;
                    params.ConfirmationThreshold = 0.866501524619089;
                    params.DeletionThreshold     = 0.515993052659001;
                    params.DeathRate             = 0.374056886065844;
            
                case 'test_data_junc4'
                    % 为路口4设置不同的参数
                    params.AssignmentThreshold   = [12.0330472887580 35.4772047804730];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.850992633252816;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 5.12654967742099e-08;
                    params.NewTargetDensity      = 1.16335974991717e-07;
                    params.ConfirmationThreshold = 0.877240524328496;
                    params.DeletionThreshold     = 0.513808561871926;
                    params.DeathRate             = 0.447659502700140;
            
                case 'test_data_junc5'
                    % 为路口5设置不同的参数
                    params.AssignmentThreshold   = [9.64160061922475 22.9439881814141];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.821602914776620;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 1.26150090915959e-07;
                    params.NewTargetDensity      = 4.72626735460624e-07;
                    params.ConfirmationThreshold = 0.884787580569779;
                    params.DeletionThreshold     = 0.500236998917005;
                    params.DeathRate             = 0.633968708808360;
            
                otherwise
                    error('未知的路口名称: %s. 请使用 junc1 到 junc5', juncName);
            end

        case 'Town10HD_Opt'
            switch juncName
                case 'test_data_junc1'
                    params.AssignmentThreshold   = [14.6979127046354 59.4320158790005];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.758093156059073;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 1.07427576047953e-07;
                    params.NewTargetDensity      = 1.62405306444881e-07;
                    params.ConfirmationThreshold = 0.893053619243481;
                    params.DeletionThreshold     = 0.477080378123755;
                    params.DeathRate             = 0.629968213778632;
            
                case 'test_data_junc2'
                    % 为路口2设置不同的参数
                    params.AssignmentThreshold   = [2.70917790011311 58.7909920491904];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.893444154077815;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 3.95521738360293e-07;
                    params.NewTargetDensity      = 5.56515700807898e-07;
                    params.ConfirmationThreshold = 0.985239270992192;
                    params.DeletionThreshold     = 0.536268471712125;
                    params.DeathRate             = 0.656012871917509;
            
                case 'test_data_junc3'
                    % 为路口3设置不同的参数
                    params.AssignmentThreshold   = [2.06330547100064 23.1584216661660];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.863209193340532;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 1.46425470467113e-07;
                    params.NewTargetDensity      = 7.17310143105499e-07;
                    params.ConfirmationThreshold = 0.953157284173338;
                    params.DeletionThreshold     = 0.507176124383167;
                    params.DeathRate             = 0.354818528953035;
            
                case 'test_data_junc4'
                    % 为路口4设置不同的参数
                    params.AssignmentThreshold   = [2.19489305159653 19.6894953874025];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.733420638716348;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 5.80498225895906e-08;
                    params.NewTargetDensity      = 1.78791519188703e-07;
                    params.ConfirmationThreshold = 0.891786563091118;
                    params.DeletionThreshold     = 0.530538681895739;
                    params.DeathRate             = 0.635792344151171;
            
                case 'test_data_junc5'
                    % 为路口5设置不同的参数
                    params.AssignmentThreshold   = [2.01303727420413 34.5997879316485];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.898126960859168;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 1.26988768554027e-08;
                    params.NewTargetDensity      = 1.11797792447531e-07;
                    params.ConfirmationThreshold = 0.898713815042262;
                    params.DeletionThreshold     = 0.506366285155928;
                    params.DeathRate             = 0.452428382735471;
            
                otherwise
                    error('未知的路口名称: %s. 请使用 junc1 到 junc5', juncName);
            end

        case 'HutbCarlaCity'
            switch juncName
                case 'test_data_junc1'
                    params.AssignmentThreshold   = [8.33986933652330 36.1806313725467];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.844872611486502;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 9.95388850018393e-07;
                    params.NewTargetDensity      = 3.12408892191620e-06;
                    params.ConfirmationThreshold = 0.981127396532948;
                    params.DeletionThreshold     = 0.364376984845710;
                    params.DeathRate             = 0.514682693665362;
            
                case 'test_data_junc2'
                    % 为路口2设置不同的参数
                    params.AssignmentThreshold   = [14.1997032399465 33.4290599054048];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.736234517084534;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 2.60723933654545e-08;
                    params.NewTargetDensity      = 1.02807175633671e-07;
                    params.ConfirmationThreshold = 0.856114247757087;
                    params.DeletionThreshold     = 0.471478019782260;
                    params.DeathRate             = 0.699002744504876;
            
                case 'test_data_junc3'
                    % 为路口3设置不同的参数
                    params.AssignmentThreshold   = [14.1256531830311 16.9084836910861];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.754210754829492;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 1.96105871256101e-07;
                    params.NewTargetDensity      = 3.55028091695583e-07;
                    params.ConfirmationThreshold = 0.956404596885126;
                    params.DeletionThreshold     = 0.314803198882152;
                    params.DeathRate             = 0.589434061800313;
            
                case 'test_data_junc4'
                    % 为路口4设置不同的参数
                    params.AssignmentThreshold   = [9.77582468875179 57.8523808378440];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.824881445833747;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 2.34752275061848e-07;
                    params.NewTargetDensity      = 2.37215439655123e-07;
                    params.ConfirmationThreshold = 0.801254961875805;
                    params.DeletionThreshold     = 0.324245712583533;
                    params.DeathRate             = 0.554904569931388;
            
                case 'test_data_junc5'
                    % 为路口5设置不同的参数
                    params.AssignmentThreshold   = [9.03027323538602 15.8250669083342];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.768828312082668;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 9.93120431926768e-07;
                    params.NewTargetDensity      = 2.95562330930627e-06;
                    params.ConfirmationThreshold = 0.830724721183549;
                    params.DeletionThreshold     = 0.359199882310102;
                    params.DeathRate             = 0.522982810722664;

                otherwise
                    error('未知的路口名称: %s. 请使用 junc1 到 junc5', juncName);
            end

        case 'baidutest2test'
            % 参数来自 Optimization/optimization.m 的贝叶斯优化结果
            % vehicleOptResults_baidutest2test_Junc*_2026112*.mat
            switch juncName
                case 'test_data_junc1'
                    params.AssignmentThreshold   = [3.68082971813543 21.2109716427843];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.879166349389714;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 5.75622989376316e-07;
                    params.NewTargetDensity      = 2.11200708018663e-06;
                    params.ConfirmationThreshold = 0.97196638478323;
                    params.DeletionThreshold     = 0.543438382920476;
                    params.DeathRate             = 0.510467550584688;

                case 'test_data_junc2'
                    params.AssignmentThreshold   = [3.18728736903263 28.9417412816116];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.886038429837801;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 6.02332552977208e-08;
                    params.NewTargetDensity      = 1.64629217973636e-07;
                    params.ConfirmationThreshold = 0.814185412343371;
                    params.DeletionThreshold     = 0.568441605283703;
                    params.DeathRate             = 0.41226904184001;

                case 'test_data_junc3'
                    params.AssignmentThreshold   = [8.61161134552126 19.2520508356501];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.855274735358681;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 4.79335452132571e-07;
                    params.NewTargetDensity      = 5.59214166261086e-07;
                    params.ConfirmationThreshold = 0.862307905348273;
                    params.DeletionThreshold     = 0.328428737707265;
                    params.DeathRate             = 0.546009979208182;

                case 'test_data_junc4'
                    params.AssignmentThreshold   = [11.2489971243509 17.7624939378559];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.886470512225315;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 4.23716832234256e-07;
                    params.NewTargetDensity      = 2.96097202688687e-06;
                    params.ConfirmationThreshold = 0.940736466849093;
                    params.DeletionThreshold     = 0.464280432950317;
                    params.DeathRate             = 0.57771659528138;

                case 'test_data_junc5'
                    params.AssignmentThreshold   = [14.5884426079478 42.3881303497674];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.842837699094537;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 3.45332680514213e-07;
                    params.NewTargetDensity      = 5.28948799632866e-07;
                    params.ConfirmationThreshold = 0.984397641504263;
                    params.DeletionThreshold     = 0.557385989797864;
                    params.DeathRate             = 0.655207497650188;

                otherwise
                    error('未知的路口名称: %s. 请使用 junc1 到 junc5', juncName);
            end

        case 'Town05'
            switch juncName
                case 'test_data_junc1'
                    % Town05 只采集草地行人、不生成车辆，
                    % 这里沿用 Town10HD_Opt 1 号路口的车辆参数作为默认值
                    params.AssignmentThreshold   = [14.6979127046354 59.4320158790005];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.758093156059073;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 1.07427576047953e-07;
                    params.NewTargetDensity      = 1.62405306444881e-07;
                    params.ConfirmationThreshold = 0.893053619243481;
                    params.DeletionThreshold     = 0.477080378123755;
                    params.DeathRate             = 0.629968213778632;

                otherwise
                    error('未知的路口名称: %s. 请使用 junc1', juncName);
            end
    end
end