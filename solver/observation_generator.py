import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
from pathlib import Path
from typing import Optional
from datetime import datetime
from solver.data_processor import DataProcessor, Observation
import numpy as np

N_USERS = 60


class ObservationGenerator(DataProcessor):
    
    def __init__(self, dataset_dir, bin_size, minimum_duration, n_obs,stationary_thresh=0.8, leftover_thresh=0.5):
        '''
        dataset_dir: relative directory of dataset (do not add / in the end of the dir)
        bin_size: size of observation unit in minutes
        minimum_duration: acceptable minimum duration (in mins) for valid observation sequence. (valid academic session)
        stationary_thresh: acceptable proportion of stationary time over session time
        '''
        self.dir = dataset_dir
        self.bin_size = bin_size
        self.prop_station = stationary_thresh
        self.sec_duration = minimum_duration*60
        self.leftover_thresh = leftover_thresh
        self.n_obs = n_obs
        self.u_wifi_locs, self.u_actvtys, self.u_phonelocks = self._load_data()
        self.academic_locs = [
            # libraries & dedicated wtudy centers
            "baker-berry",
            "sanborn",
            "dana-library",
            "feldberg_library",
            "library-default-services",
            "carson-tech_services",
            # arts & sciences academic buildings
            "dartmouth_hall",
            "wentworth",
            "batrlett",
            "thornton",
            "reed",
            "kemeny",
            "silsby-rocky",
            "sudikoff",
            "moore",
            "fairchild",
            "steele",
            "burke",
            "lsb",
            "carpenterhall",
            "websterhall",
            "maclean",
            "cummings",
            "murdough",
            "vail",
            "remsen",
            "hopkins",
            "vac",
            # graduate school & residential learning commons (Tuck / Thayer)
            "Tuck_hall",
            "byrnehall",
            "chasehall",
            "woodburyhall",
            "buchanan",
            "whittemore",
            "tllc",
            "tllc-raether",
            "thayer_secure"
        ]
        

    def generate_observations_proportion(self, user_id):
        '''
        user_id: values 00 through 60 (though there are missing ones)
        '''
        # print(self.u_wifi_locs)
        study_sessions = self._generate_study_sessions(
            loc_df=self.u_wifi_locs[user_id],
            actvy_df=self.u_actvtys[user_id],
            sec_duration=self.sec_duration,
            prop_station=self.prop_station
        )
        p_locked_df = self.u_phonelocks[user_id]
        return self._generate_oberservations(study_sessions, p_locked_df)

    def generate_observations_encoded(self) -> list[Observation]:
        '''
        parameters:
            user_id: values 00 through 60 (though there are missing ones)
            n_obs: 
                - 3 if bins are "small"
                    - 0: 0% activity
                    - 1: between activity
                    - 2: 100% activity
                - 4 if bins are "larger"
                    - 0: 0% activity
                    - 1: <= 50% activity
                    - 2: > 50% activity
                    - 3: 100% activity
        returns:
            list of observation sequences representing an academic session
        '''
        


        obeservations = []
        if self.n_obs == 3:
            for user_id in range(N_USERS):
                user_obs_prop = self.generate_observations_proportion(user_id)
                labels = ["0% activity", "between activity", "100% activity"]
                for seq_props in user_obs_prop:
                    arr = np.array(seq_props)
                    mask = np.where(arr == 1)[0]
                    if mask.size != 0:
                        arr[mask] = 2
                    mask = np.where((arr != 0) & (arr != 2))[0]
                    if mask.size != 0:
                        arr[mask] = 1
                    obeservations.append(Observation(np.array(arr.tolist()), self.n_obs, labels, metadata={"user_id": user_id}))
                return obeservations

        labels = ["0% activity", "<= 50% activity", "> 50% activity" , "100% activity"]
        for user_id in range(N_USERS):
            user_obs_prop = self.generate_observations_proportion(user_id)
            for seq_props in user_obs_prop:
                
                arr = np.array(seq_props)

                is_none = arr == 0
                below_half = arr <= 0.5
                above_half = arr > 0.5
                is_full = arr == 1

                if is_full.size != 0:
                    if above_half.size != 0:
                        arr[~is_full & above_half] = 2
                    arr[is_full] = 3
                if is_none.size != 0:
                    if below_half.size != 0:
                        arr[~is_none & below_half] = 1
                    arr[is_none] = 0

                obeservations.append(Observation(np.array(arr.tolist()), self.n_obs, labels, metadata={"user_id": user_id}))
        return obeservations


    def process_data(self) -> list[Observation] :
        return self.generate_observations_encoded()

    def _load_data(self):
        u_wifi_locs = [] 
        u_actvys = []
        u_phonelocks = []
        for i in range(60):
            try:
                u_id = i if len(str(i)) > 1 else '0'+str(i)
                # location df for all students
                df = pd.read_csv(f'{self.dir}/sensing/wifi_location/wifi_location_u{u_id}.csv', index_col=False)
                temp = df['location'].str.split('[')
                proximity, location = temp.str[0], temp.str[1].str[:-1]
                df['location'] = location.str.replace(';',',').str.strip(' ').str.rstrip(',').astype(str)
                df['proximity'] = proximity.astype(str)
                u_wifi_locs.append(df)
        
                # activity df for all students
                u_actvys.append(pd.read_csv(f'{self.dir}/sensing/activity/activity_u{u_id}.csv', index_col=False).rename(
                    columns={'timestamp': 'time', ' activity inference': 'inference'}
                ))
        
                # phone_lock df for all students
                u_phonelocks.append(pd.read_csv(f'{self.dir}/sensing/phonelock/phonelock_u{u_id}.csv', index_col=False))
                
            except FileNotFoundError:
                pass # print(f'{u_id} does not exist')
        
        return u_wifi_locs, u_actvys, u_phonelocks


    def _session_filter(self, study_sessions, actvy_df, prop_station=0.8):
        idx_list = []
        for i, session in enumerate(study_sessions):
            start_time, end_time = session[2], session[3]
            session_idx = np.where((actvy_df['time'] >= start_time) & (actvy_df['time'] <= end_time))[0]
            session_actvy = actvy_df.iloc[session_idx]
            dist = session_actvy['inference'].value_counts()
            if dist[0]/dist.sum() >= prop_station:
                idx_list.append(i)
    
        return study_sessions[idx_list]

    
    def _generate_study_sessions(self, loc_df, actvy_df, sec_duration, prop_station=0.8):
        tracker_started = False
        s_idx = None
        e_idx = None
        curr_loc = None
        study_sessions = []
    
        for i, (prox, loc) in enumerate(zip(loc_df['proximity'], loc_df['location'])):
            if not tracker_started and prox == 'in' and loc in self.academic_locs:
                tracker_started = True
                s_idx = i
                curr_loc = loc
            elif tracker_started and curr_loc not in loc.split(','):
                # if someone started moving or random wifi change is not an accident
                if prox == 'near' or curr_loc not in loc_df.iloc[i+1]['location'].split(','):
                    tracker_started = False
                    e_idx = i - 1
                    study_sessions.append([s_idx, e_idx, loc_df.iloc[s_idx]['time'], loc_df.iloc[e_idx]['time']])
        
        study_sessions = np.array(study_sessions)
        durations = study_sessions[:, 3] - study_sessions[:, 2]
        study_sessions = study_sessions[np.where(durations >= sec_duration)]
        return self._session_filter(study_sessions, actvy_df, prop_station=self.prop_station)

    
    def _generate_oberservations(self, study_sessions, p_locked_df):
        unlocked_df = pd.DataFrame({
            'start': p_locked_df['end'].iloc[:-1],
            'end': p_locked_df['start'].iloc[1:].reset_index(drop=True)
        })
        props = []
        
        for session_idx in range(study_sessions.shape[0]):
            start_time, end_time = study_sessions[session_idx, 2:]
            duration = end_time - start_time
            n_observations = duration/(self.bin_size*60)
            if duration%(self.bin_size*60) >= self.leftover_thresh: # if the leftover section is greater than half of bin size, consider it
                n_observations = math.ceil(n_observations)
            else:
                n_observations = math.floor(n_observations)
    
            session_prop = []
            for i in range(n_observations):
                idxs = [] # to keep track of activities already considered
                # has this user opened phone within the study time
                bin_start = start_time + self.bin_size*60*i
                bin_end = start_time + self.bin_size*60*(i+1)
                total_duration = 0 # of phone activity
            
                # phone opened and closed during bin
                m1 = (unlocked_df['start'] >= bin_start) & (unlocked_df['end'] <= bin_end)
                # phone opened during bin
                m2 = (unlocked_df['start'] >= bin_start) & (unlocked_df['start'] <= bin_end)
                # phone closed during bin
                m3 = (unlocked_df['end'] >= bin_start) & (unlocked_df['end'] <= bin_end)
                # phone stays unlocked during bin
                m4 = (unlocked_df['start'] <= bin_start) & (unlocked_df['end'] >= bin_end)
            
                case_1 = unlocked_df[m1]
                if not case_1.empty:
                    for idx, start, end in case_1.itertuples():
                        total_duration+=(end - start)
                        idxs.append(idx)
                    
                case_2 = unlocked_df[m2]
                if not case_2.empty:
                    for idx, start, end in case_2.itertuples():
                        if idx not in idxs:
                            total_duration+=(bin_end - start)
                            idxs.append(idx)
                    
                case_3 = unlocked_df[m3]
                if not case_3.empty:
                    for idx, start, end in case_3.itertuples():
                        if idx not in idxs:
                            total_duration+=(end - bin_start)
                            idxs.append(idx)
            
                case_4 = unlocked_df[m4]
                if not case_4.empty:
                    for idx, start, end in case_4.itertuples():
                        if idx not in idxs:
                            total_duration+=(bin_end - bin_start)
                            idxs.append(idx)
            
                session_prop.append(round(total_duration/(bin_end - bin_start), 5).item())
    
            props.append(session_prop)
    
        return props

ROOT = Path(__file__).resolve().parents[1]

if __name__ == '__main__':
    obs_generator = ObservationGenerator(
        dataset_dir=str(ROOT / "dataset"),
        bin_size=15,
        minimum_duration=30,
        user_id=2, 
        n_obs=3
    )

    user_obs_prop = obs_generator.generate_observations_encoded()
    for row in user_obs_prop:
        # each row in an "academic" session broken into the bin size squences
        print(row)


