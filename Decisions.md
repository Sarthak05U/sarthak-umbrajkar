Technical Decisions : 
1. Technician's visit : S04 

    I would prioritize station 4(foothills community garden) for the visit of technican. This is beacuse 4 issues can be resolved without a field visit to stations at station 6,2,8 and station 5. So the hardware issues are station 4's temperature overheating, station 3 probe glitches and station 7 replacement of anemometer. 

    Work plan for S04 : 
    1. Radiation shiled inspection : Check for paint blocking the airflow .Also check heat reflection happening due to newly painted fence. Compare readings and take a call.

    2. Repair : Replace the shield plates which are clogged, or move the shield away from fence and compare the readings.

    S04 has highest priority its temperature bias is directly affecting the spring climate summary. Also it gets worse due to increasing sunlight.


2. Least Certain Decision : S07 Wind Data
    After March 26 , anemometer replacement , S07 median wind ration against foorhills peers dropped from 1.01 to 0.258.

    A ratio close to 1/3.6 = 0.278 suggests the logger may have switched from km/h to m/s. If so, multiplying the readings could recover 16 days of data.

    However, the maintenance note confirms that a different-brand sensor was installed. The post-swap regression has a low R² = 0.31 and a negative intercept (-0.30 km/h), suggesting differences in calibration and mechanical startup threshold.

    My decision is to exclude the affected data rather than apply an uncertain correction.

3. Where the AI was wrong : 
    Incorrect file loading. The initial EDA script used pack_dir.rglob("*.csv"), which picked up stations.csv and incorrectly treated it as S01 telemetry, overwriting data/S01.csv. I caught this when the script reported 0/8 timestamps parsed and S01 appeared empty in the summary

    Missed pressure step: The first version of check.py used a 24-sample rolling median to detect sudden changes. This spread S02's +6.69 hPa jump across multiple samples, so the detector missed it. After comparing flags.csv with the March 21 maintenance log, I replaced the method with a piecewise L1 changepoint split on sea-level-adjusted pressure residuals.

4. Scaling to 500 Unattended Stations

    For a 500-station network, I would make three main changes:

    Replace the network-wide median with geographic and elevation-based k-NN peer groups to account for local climate differences.

    Add root-cause suppression so outages, battery reboots, and clock jumps automatically mute related alerts.

    Rank issues in a weekly maintenance queue based on ongoing impact rather than raw flag counts.

    I would stop manually reviewing every flag, alerting on isolated single-sample spikes, and reporting low-impact GPS dropouts.

5. Solar Noon at S04: 20 March 2025
    Using stations.csv and S04.nmea, S04's longitude is 105.146° W.

    Earth rotates 15° per hour, or 4 minutes per degree:

    105.146 × 4 = 420.58 minutes ≈ 7 h 01 min

    Since S04 is west of Greenwich, mean solar noon is approximately 19:01 UTC. Applying the Equation of Time correction of approximately -7.5 minutes for March 20 gives an estimated solar noon of 19:08 UTC (approximately 1:08 PM MDT).