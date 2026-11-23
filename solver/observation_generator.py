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
SESSION_BOUNDARY = "session boundary"


class ObservationGenerator(DataProcessor):
    
    def __init__(self, dataset_dir):
        super().__init__(dataset_dir)
        self.u_wifi_locs = {}
        self.u_actvtys = {}
        self.u_phonelocks = {}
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

    def available_user_ids(self) -> list[int]:
        wifi_dir = Path(self.dir) / "sensing" / "wifi_location"
        return sorted(int(path.stem.rsplit("_u", 1)[-1]) for path in wifi_dir.glob("wifi_location_u*.csv"))

    @staticmethod
    def concatenate_with_session_boundaries(observations: list[Observation]) -> Observation:
        """Join sessions in order, with one extra symbol between each pair.

        That symbol is the end of one session and the beginning of the next, so the
        chain does not treat the gap as an activity-to-activity transition.
        """
        pieces = []
        n_sessions = 0
        boundary = observations[0].dimensions
        for observation in observations:
            sequence = np.asarray(observation.observations, dtype=int)
            if sequence.size == 0:
                continue
            if pieces:
                pieces.append(np.array([boundary], dtype=int))
            pieces.append(sequence)
            n_sessions += 1
        descriptions = list(observations[0].descriptions or [])
        descriptions.append(SESSION_BOUNDARY)
        return Observation(
            observations=np.concatenate(pieces),
            dimensions=boundary + 1,
            descriptions=descriptions,
            metadata={
                **observations[0].metadata,
                "n_sessions": n_sessions,
                "session_boundary": boundary,
            },
        )

    def generate_observations_encoded(self, user_id: Optional[int] = None) -> list[Observation]:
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
        user_ids = self.available_user_ids() if user_id is None else [user_id]
        if self.n_obs == 3:
            for current_user_id in user_ids:
                if not self._load_user(current_user_id):
                    continue
                user_obs_prop = self.generate_observations_proportion(current_user_id)
                labels = ["0% activity", "between activity", "100% activity"]
                for seq_props in user_obs_prop:
                    arr = np.array(seq_props)
                    mask = np.where(arr == 1)[0]
                    if mask.size != 0:
                        arr[mask] = 2
                    mask = np.where((arr != 0) & (arr != 2))[0]
                    if mask.size != 0:
                        arr[mask] = 1
                    obeservations.append(Observation(arr.astype(int), self.n_obs, labels, metadata={"user_id": current_user_id}))
            return obeservations

        labels = ["0% activity", "<= 50% activity", "> 50% activity" , "100% activity"]
        for current_user_id in user_ids:
            if not self._load_user(current_user_id):
                continue
            user_obs_prop = self.generate_observations_proportion(current_user_id)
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

                obeservations.append(Observation(arr.astype(int), self.n_obs, labels, metadata={"user_id": current_user_id}))
        return obeservations


    def process_data(
        self,
        user_id: Optional[int] = None,
        *,
        n_obs: int,
        bin_size: int,
        minimum_duration: int,
        stationary_thresh: float,
        leftover_thresh: float,
    ) -> list[Observation]:
        self.n_obs = n_obs
        self.bin_size = bin_size
        self.sec_duration = minimum_duration * 60
        self.prop_station = stationary_thresh
        self.leftover_thresh = leftover_thresh
        return self.generate_observations_encoded(user_id)

    def users(
        self,
        user_id: Optional[int] = None,
        *,
        n_obs: int,
        bin_size: int,
        minimum_duration: int,
        stationary_thresh: float,
        leftover_thresh: float,
    ) -> dict:
        """One joined sequence per student, and for each student the others as testing sequences."""
        observations = self.process_data(
            user_id,
            n_obs=n_obs,
            bin_size=bin_size,
            minimum_duration=minimum_duration,
            stationary_thresh=stationary_thresh,
            leftover_thresh=leftover_thresh,
        )
        sessions_by_user = {}
        for observation in observations:
            sessions_by_user.setdefault(observation.metadata["user_id"], []).append(observation)
        joined = {
            current_user_id: self.concatenate_with_session_boundaries(sessions)
            for current_user_id, sessions in sessions_by_user.items()
        }
        splits = {}
        for current_user_id, training in joined.items():
            testing = [sequence for other_user_id, sequence in joined.items() if other_user_id != current_user_id]
            splits[current_user_id] = {"training": training, "testing": testing}
        return {"users": splits}

    def session_splits(
        self,
        train_fraction: float = 0.5,
        user_id: Optional[int] = None,
        *,
        n_obs: int,
        bin_size: int,
        minimum_duration: int,
        stationary_thresh: float,
        leftover_thresh: float,
    ) -> dict:
        """Earlier sessions of each student, joined, are training. The remainder, joined, is testing.

        train_fraction is the share of sessions used for training, so 0.5 is half and 0.75 is three quarters.
        A student with fewer than two sessions is left out.
        """
        observations = self.process_data(
            user_id,
            n_obs=n_obs,
            bin_size=bin_size,
            minimum_duration=minimum_duration,
            stationary_thresh=stationary_thresh,
            leftover_thresh=leftover_thresh,
        )
        sessions_by_user = {}
        for observation in observations:
            sessions_by_user.setdefault(observation.metadata["user_id"], []).append(observation)
        splits = {}
        for current_user_id, sessions in sessions_by_user.items():
            nonempty = [session for session in sessions if len(session.observations)]
            if len(nonempty) < 2:
                continue
            cut = int(len(nonempty) * train_fraction)
            cut = min(max(cut, 1), len(nonempty) - 1)
            splits[current_user_id] = {
                "training": self.concatenate_with_session_boundaries(nonempty[:cut]),
                "testing": [self.concatenate_with_session_boundaries(nonempty[cut:])],
            }
        return {"users": splits}

    def _load_user(self, user_id: int) -> bool:
        if user_id in self.u_wifi_locs:
            return True
        u_id = f"{user_id:02d}"
        try:
            df = pd.read_csv(f'{self.dir}/sensing/wifi_location/wifi_location_u{u_id}.csv', index_col=False)
            temp = df['location'].str.split('[')
            proximity, location = temp.str[0], temp.str[1].str[:-1]
            df['location'] = location.str.replace(';',',').str.strip(' ').str.rstrip(',').astype(str)
            df['proximity'] = proximity.astype(str)
            self.u_wifi_locs[user_id] = df
            self.u_actvtys[user_id] = pd.read_csv(
                f'{self.dir}/sensing/activity/activity_u{u_id}.csv', index_col=False
            ).rename(columns={'timestamp': 'time', ' activity inference': 'inference'})
            self.u_phonelocks[user_id] = pd.read_csv(
                f'{self.dir}/sensing/phonelock/phonelock_u{u_id}.csv', index_col=False
            )
        except FileNotFoundError:
            self._release_user(user_id)
            return False
        return True

    def _release_user(self, user_id: int) -> None:
        self.u_wifi_locs.pop(user_id, None)
        self.u_actvtys.pop(user_id, None)
        self.u_phonelocks.pop(user_id, None)


    def _session_filter(self, study_sessions, actvy_df, prop_station=0.8):
        idx_list = []
        for i, session in enumerate(study_sessions):
            start_time, end_time = session[2], session[3]
            session_idx = np.where((actvy_df['time'] >= start_time) & (actvy_df['time'] <= end_time))[0]
            session_actvy = actvy_df.iloc[session_idx]
            dist = session_actvy['inference'].value_counts()
            total = dist.sum()
            stationary = dist.get(0, 0)
            if total and stationary / total >= prop_station:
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
                has_next = i + 1 < len(loc_df)
                next_still_here = has_next and curr_loc in str(loc_df.iloc[i + 1]['location']).split(',')
                if prox == 'near' or not next_still_here:
                    tracker_started = False
                    e_idx = i - 1
                    study_sessions.append([s_idx, e_idx, loc_df.iloc[s_idx]['time'], loc_df.iloc[e_idx]['time']])

        if not study_sessions:
            return np.empty((0, 4))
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
    obs_generator = ObservationGenerator(dataset_dir=str(ROOT / "dataset"))
    user_obs_prop = obs_generator.process_data(
        user_id=2,
        n_obs=3,
        bin_size=15,
        minimum_duration=30,
        stationary_thresh=0.8,
        leftover_thresh=0.5,
    )
    for row in user_obs_prop:
        # each row in an "academic" session broken into the bin size squences
        print(row)


