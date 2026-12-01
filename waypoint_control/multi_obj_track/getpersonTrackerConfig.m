function params = getpersonTrackerConfig(mapName, juncName)
    % 定义所有路口的跟踪器的超参数
    
    switch mapName
        case 'Town01'
            switch juncName
                case 'test_data_junc1'
                    params.AssignmentThreshold   = [1.11739583095735 15.8814219908511];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.937595606689869;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 8.04249655499483e-06;
                    params.NewTargetDensity      = 1.09325783874401e-05;
                    params.ConfirmationThreshold = 0.903053308146516;
                    params.DeletionThreshold     = 0.230258687740478;
                    params.DeathRate             = 0.669498250122228;
            
                case 'test_data_junc2'
                    % 为路口2设置不同的参数
                    params.AssignmentThreshold   = [2.72230123533656 12.5460227030653];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.855289312694044;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 0.000659240337500979;
                    params.NewTargetDensity      = 0.000591231580808432;
                    params.ConfirmationThreshold = 0.940741177165994;
                    params.DeletionThreshold     = 0.297490584524257;
                    params.DeathRate             = 0.538205842603255;
            
                case 'test_data_junc3'
                    % 为路口3设置不同的参数
                    params.AssignmentThreshold   = [5.87125909919786 13.5728780546997];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.873117008982223;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 3.07835010027278e-05;
                    params.NewTargetDensity      = 0.000121908770381848;
                    params.ConfirmationThreshold = 0.930240067544257;
                    params.DeletionThreshold     = 0.341832017924167;
                    params.DeathRate             = 0.324585970621323;
            
                case 'test_data_junc4'
                    % 为路口4设置不同的参数
                    params.AssignmentThreshold   = [2.69528199852330 16.8774441871042];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.944717414070525;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 0.000993755299533813;
                    params.NewTargetDensity      = 0.00133720921785614;
                    params.ConfirmationThreshold = 0.630242583825310;
                    params.DeletionThreshold     = 0.348875601893628;
                    params.DeathRate             = 0.610313578638342;
            
                case 'test_data_junc5'
                    % 为路口5设置不同的参数
                    params.AssignmentThreshold   = [3.38369163501663 16.0807146788425];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.706273201335009;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 0.000791779468725156;
                    params.NewTargetDensity      = 0.00147091618224815;
                    params.ConfirmationThreshold = 0.945146473586896;
                    params.DeletionThreshold     = 0.487301452073911;
                    params.DeathRate             = 0.617210877411384;
            
                otherwise
                    error('未知的路口名称: %s. 请使用 junc1 到 junc5', juncName);
            end

        case 'Town10HD_Opt'
            switch juncName
                case 'test_data_junc1'
                    params.AssignmentThreshold   = [3.95474239120096 15.9538018552425];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.585278673310508;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 0.000983360286192015;
                    params.NewTargetDensity      = 0.00112332609659550;
                    params.ConfirmationThreshold = 0.847521738320261;
                    params.DeletionThreshold     = 0.203288530880363;
                    params.DeathRate             = 0.616998616792471;
            
                case 'test_data_junc2'
                    % 为路口2设置不同的参数
                    params.AssignmentThreshold   = [8.466252929125072 10.3258395323113];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.946991662899689;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 0.000603575512544274;
                    params.NewTargetDensity      = 0.000284770718893464;
                    params.ConfirmationThreshold = 0.664834388195429;
                    params.DeletionThreshold     = 0.293972520542182;
                    params.DeathRate             = 0.308886871217613;
            
                case 'test_data_junc3'
                    % 为路口3设置不同的参数
                    params.AssignmentThreshold   = [5.46840649097910 12.0147643384456];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.948425757123005;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 6.08205948444001e-05;
                    params.NewTargetDensity      = 3.20349625616238e-05;
                    params.ConfirmationThreshold = 0.927170093641791;
                    params.DeletionThreshold     = 0.270371447938259;
                    params.DeathRate             = 0.497036702907582;
            
                case 'test_data_junc4'
                    % 为路口4设置不同的参数
                    params.AssignmentThreshold   = [5.09143609475520 14.6513605639033];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.940947140309850;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 0.000925689065965876;
                    params.NewTargetDensity      = 0.000647926094117131;
                    params.ConfirmationThreshold = 0.932979781645390;
                    params.DeletionThreshold     = 0.324245224023571;
                    params.DeathRate             = 0.589126950104935;
            
                case 'test_data_junc5'
                    % 为路口5设置不同的参数
                    params.AssignmentThreshold   = [1.02539975584865 10.6721331848200];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.849872138605751;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 0.000794584885039360;
                    params.NewTargetDensity      = 0.000543015572109355;
                    params.ConfirmationThreshold = 0.939932427989970;
                    params.DeletionThreshold     = 0.284493087829871;
                    params.DeathRate             = 0.541236893414176;
            
                otherwise
                    error('未知的路口名称: %s. 请使用 junc1 到 junc5', juncName);
            end

        case 'HutbCarlaCity'
            switch juncName
                case 'test_data_junc1'
                    params.AssignmentThreshold   = [3.29019966746201 5.20051015544721];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.799498399329098;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 0.00117742854196387;
                    params.NewTargetDensity      = 0.000520024170289272;
                    params.ConfirmationThreshold = 0.835387286417635;
                    params.DeletionThreshold     = 0.114314875200130;
                    params.DeathRate             = 0.775262991820542;
            
                case 'test_data_junc2'
                    % 为路口2设置不同的参数
                    params.AssignmentThreshold   = [5.05876515169249 16.0165668135300];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.833751973694059;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 0.000966891113612540;
                    params.NewTargetDensity      = 0.00100052018402347;
                    params.ConfirmationThreshold = 0.948569562318262;
                    params.DeletionThreshold     = 0.207267059644079;
                    params.DeathRate             = 0.413672578414304;
            
                case 'test_data_junc3'
                    % 为路口3设置不同的参数
                    params.AssignmentThreshold   = [7.90971871794943 11.8816428142020];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.917957518421427;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 0.000949067244284934;
                    params.NewTargetDensity      = 0.000594533560972845;
                    params.ConfirmationThreshold = 0.941140807666159;
                    params.DeletionThreshold     = 0.248032468511061;
                    params.DeathRate             = 0.562725856839778;
            
                case 'test_data_junc4'
                    % 为路口4设置不同的参数
                    params.AssignmentThreshold   = [9.07839574911748 13.1596301828909];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.931074794844520;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 0.000379279368337218;
                    params.NewTargetDensity      = 0.000394514848007303;
                    params.ConfirmationThreshold = 0.606629854194746;
                    params.DeletionThreshold     = 0.580145852893850;
                    params.DeathRate             = 0.681063194545668;
            
                case 'test_data_junc5'
                    % 为路口5设置不同的参数
                    params.AssignmentThreshold   = [9.99214247879570 19.7264722366053];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.932419145566829;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 3.00171979342977e-05;
                    params.NewTargetDensity      = 2.97140434108628e-05;
                    params.ConfirmationThreshold = 0.636685081826180;
                    params.DeletionThreshold     = 0.222287805568204;
                    params.DeathRate             = 0.609535487414596;

                otherwise
                    error('未知的路口名称: %s. 请使用 junc1 到 junc5', juncName);
            end

        case 'baidutest2test'
            % 参数来自 Optimization/optimization.m 的贝叶斯优化结果
            % personOptResults_baidutest2test_Junc*_2026112*.mat
            switch juncName
                case 'test_data_junc1'
                    params.AssignmentThreshold   = [5.56241269831111 18.60692552205];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.901557107211397;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 0.000958038369979452;
                    params.NewTargetDensity      = 0.000585421889486875;
                    params.ConfirmationThreshold = 0.90178301885129;
                    params.DeletionThreshold     = 0.240141067620647;
                    params.DeathRate             = 0.33094753337586;

                case 'test_data_junc2'
                    params.AssignmentThreshold   = [5.08446093126088 19.2514019712842];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.85560531896276;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 4.33400939966809e-05;
                    params.NewTargetDensity      = 0.000520942709115099;
                    params.ConfirmationThreshold = 0.941253002843146;
                    params.DeletionThreshold     = 0.591825540852947;
                    params.DeathRate             = 0.688055859966406;

                case 'test_data_junc3'
                    params.AssignmentThreshold   = [6.6832621880114 11.0619189584178];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.809099866950052;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 0.000868074008652088;
                    params.NewTargetDensity      = 0.00398406690946761;
                    params.ConfirmationThreshold = 0.93120314254783;
                    params.DeletionThreshold     = 0.556316870547372;
                    params.DeathRate             = 0.590965645016622;

                case 'test_data_junc4'
                    params.AssignmentThreshold   = [6.93194617032232 18.6903519067788];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.525026108187804;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 6.08411842353614e-05;
                    params.NewTargetDensity      = 8.37899186265315e-05;
                    params.ConfirmationThreshold = 0.949135664045663;
                    params.DeletionThreshold     = 0.255889370214297;
                    params.DeathRate             = 0.453286272880329;

                case 'test_data_junc5'
                    params.AssignmentThreshold   = [9.9766111639773 16.8402697292669];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.810734558159056;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 2.28306960214053e-06;
                    params.NewTargetDensity      = 1.03809479247849e-05;
                    params.ConfirmationThreshold = 0.791680458670558;
                    params.DeletionThreshold     = 0.504664144067912;
                    params.DeathRate             = 0.319427095546461;

                otherwise
                    error('未知的路口名称: %s. 请使用 junc1 到 junc5', juncName);
            end

        case 'Town05'
            switch juncName
                case 'test_data_junc1'
                    % Town05 以草地行人为主要跟踪目标，
                    % 这里沿用 Town10HD_Opt 1 号路口的行人参数作为默认值
                    params.AssignmentThreshold   = [3.95474239120096 15.9538018552425];
                    params.MaxNumTracks          = 500;
                    params.DetectionProbability  = 0.585278673310508;
                    params.MaxNumEvents          = 50;
                    params.ClutterDensity        = 0.000983360286192015;
                    params.NewTargetDensity      = 0.00112332609659550;
                    params.ConfirmationThreshold = 0.847521738320261;
                    params.DeletionThreshold     = 0.203288530880363;
                    params.DeathRate             = 0.616998616792471;

                otherwise
                    error('未知的路口名称: %s. 请使用 junc1', juncName);
            end
    end
end