"""Verbatim copy of the method cells of the original notebook.ipynb (cells 3, 5, 7, 9-12).

Used only by test_bbo_equivalence.py to prove the package behaves exactly like the
notebook did. Do not import this from library code.
"""
import numpy as np, pandas as pd
from collections import deque
from scipy.stats import norm


from minihawks._vendor.hawkeslib import MultivariateExpHawkesProcess as MVH
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.inspection import permutation_importance

def BBO_1_preproccess(path): 
    df = pd.read_csv(path, compression='zstd')
    df = df.dropna(axis=0)

    df.drop(['bid_ct_00', 'ask_ct_00', 'ts_event', 
            'publisher_id', 'instrument_id', 
            'rtype', 'flags', 'symbol', 'sequence'], axis =1, inplace=True) 

    df['ts_recv'] =pd.to_datetime(df['ts_recv'], utc=True)
    df['ts_recv'] = df['ts_recv'].dt.tz_convert('US/Eastern')
    
    # Remove any trading before hours 
    df = df[df['ts_recv'].dt.hour > 8]

    df = df[100::] # Remove some noise in the first transcations 

    temp_df = (
        df.add_suffix('_curr')
        .join(df.shift(1).add_suffix('_prev'))
        )
    # no_change = (tem_['bid_px_00_curr'] == tem_['bid_px_00_prev']) & (tem_['ask_px_00_curr'] == tem_['ask_px_00_prev'])

    temp_df['mid_curr'] = (temp_df['bid_px_00_curr'] + temp_df['ask_px_00_curr']) / 2
    temp_df['mid_prev'] = (temp_df['bid_px_00_prev'] + temp_df['ask_px_00_prev']) / 2

    temp_df.loc[temp_df['mid_curr']  > temp_df['mid_prev']  , 'state'] = 'MU'
    temp_df.loc[temp_df['mid_curr']  < temp_df['mid_prev']  , 'state'] = 'MD'

    temp_df.loc[(temp_df['mid_curr']  == temp_df['mid_prev']) & (temp_df['ask_sz_00_curr'] < temp_df['ask_sz_00_prev']) , 'state'] = "ADNM"
    temp_df.loc[(temp_df['mid_curr']  == temp_df['mid_prev']) & (temp_df['ask_sz_00_curr'] > temp_df['ask_sz_00_prev']) , 'state'] = "AUNM"
    temp_df.loc[(temp_df['mid_curr']  == temp_df['mid_prev']) & (temp_df['bid_sz_00_curr'] < temp_df['bid_sz_00_prev']) , 'state'] = "BDNM"
    temp_df.loc[(temp_df['mid_curr']  == temp_df['mid_prev']) & (temp_df['bid_sz_00_curr'] > temp_df['bid_sz_00_prev']) , 'state'] = "BUNM"

    temp_df.loc[temp_df['state'].isna(), 'state'] = "IDLE"

    states_df = temp_df.loc[1:len(temp_df), ['ts_recv_curr', 'state', 'mid_curr']].copy()
    states_df['time_s'] = (states_df['ts_recv_curr'] - states_df['ts_recv_curr'].iloc[0]).dt.total_seconds() 
    states_df.reset_index(drop=True, inplace=True)

    return states_df, df 

def params_to_entry(params): 
    mu_base = params[0]
    alpha = params[1]
    theta = params[2]

    record = {f"{i}{j}": alpha[i, j] 
                for i in range(alpha.shape[0]) 
                for j in range(alpha.shape[1])}

    for i in range(len(mu_base)): record['mu_' + str(i)] = mu_base[i]
    record['theta'] = theta 
    return record

def get_feature_frames(hwk): 
    
    # Extract hawke feature names 
    feature_hist_arr = np.array(hwk.feature_hist)
    n_states = hwk.num_states
    states = hwk.active_states  # ['MU', 'MD', 'ADNM', ...] in your example

    # 1. Hawkes-related features (vector-valued per state)
    # You can use either indices or state names; I’d use state labels so you can read them later.
    hawkes_names = []

    # current intensities
    hawkes_names.extend([f"lam_{s}" for s in states])

    # compensated intensities
    hawkes_names.extend([f"lam_comp_{s}" for s in states])

    # expected arrivals in [t, t+h]
    hawkes_names.extend([f"exp_arrivals_h_{s}" for s in states])

    # compensated expected arrivals
    hawkes_names.extend([f"exp_arrivals_h_comp_{s}" for s in states])

    # 2. Static (non-Hawkes) feature names – these must match the order of the concatenation
    static_names = [
        "intensity_spread", "intensity_spread_compensated",
        "spread", "liq_ratio",
        "OFI_inc", "OFI_cum_short", "OFI_cum_long",
        "QI",  "price_off_open",
        "price_mov_derivative_s", "vol_s", "momentum_s",
        "price_mov_derivative_l", "vol_l", "momentum_l",
        "t_cur", 'c_cur', 
        "mid_price", 'bid_sz', 'bid_px', 'ask_sz', 'ask_px'
    ]

    feature_names = hawkes_names + static_names
    raw_features_df = pd.DataFrame(feature_hist_arr, columns=feature_names)

    # drop rows with NaNs
    raw_features_df = raw_features_df[~raw_features_df.isnull().any(axis=1)].copy()

    # sort by time ON THE MAIN DF
    raw_features_df = raw_features_df.sort_values("t_cur").reset_index(drop=True)

    # Create the actual output features, compute the average of the NEXT 5s mid price 
    raw_features_df["avg_5_ticks"] = (
        raw_features_df["mid_price"]
        .shift(-1)       # start at t+1
        .iloc[::-1]
        .rolling(5)      # 5 future ticks
        .mean()
        .iloc[::-1]
    )

    # Get 10 second average 
    raw_features_df["avg_10_ticks"] = (
        raw_features_df["mid_price"]
        .shift(-1)       # start at t+1
        .iloc[::-1]
        .rolling(10)      # 10 future ticks
        .mean()
        .iloc[::-1]
    )

    # 5 second realized volalit 
    raw_features_df["log_ret"] = np.log(raw_features_df["mid_price"]).diff()
    raw_features_df["rv_5_ticks"] = (
    (raw_features_df["log_ret"].shift(-1)**2)
        .iloc[::-1]
        .rolling(5)
        .sum()     # summed squared returns
        .iloc[::-1]
    )

    # Drop NA 
    raw_features_df = raw_features_df[~raw_features_df["avg_5_ticks"].isna()].reset_index(drop=True)
    raw_features_df = raw_features_df[~raw_features_df["avg_10_ticks"].isna()].reset_index(drop=True)

    # Compute the delta between the current price, and the next 5 seconds average + again for 10 second average 
    raw_features_df["5s_price_delta"] = raw_features_df["avg_5_ticks"] - raw_features_df["mid_price"] 
    raw_features_df["10s_price_delta"] = raw_features_df["avg_10_ticks"] - raw_features_df["mid_price"] 

    # Compute time features 
    tim_arr = np.array(hwk.time_strings)
    tim_arr = tim_arr[len(tim_arr)-len(raw_features_df) :] 

    raw_features_df["time_stamp"] = tim_arr

    return raw_features_df.reset_index(drop=True) 



class hawkes_system(): 

    def __init__(self, 
                 input_buffer_window_short = 10, input_buffer_window_long = 30, 
                 residual_window=15, 
                 OFI_buffer_window_short = 10, OFI_buffer_window_long = 25, h = 5, 
                 theta = .1, hawkes_only_features = False, active_states =  ['MU', 'MD', "ADNM", "AUNM", "BDNM", "BUNM"]): 
        
        # Buffers are used for direct computations 
        # hist vectors are used for plotting later 

        # ----------- Hawkes Paramaeters 
        # Controls the functionality of only computing the hawkes intensities 
        self.hawkes_only_features  = hawkes_only_features

        # Setup default parameters, learned from previous bet fit experiments 
        self.mu = np.array([0.162854, 0.167923, 0.010609,  0.010018, 0.029403, 0.030933])

        self.a = np.array([
            [0.232029, 0.196443, 0.003183, 0.002989, 0.010576, 0.014131],
            [0.246073, 0.238171, 0.007875, 0.005970, 0.008947, 0.007436],
            [0.076636, 0.050834, 0.123685, 0.237787, 0.063663, 0.099735],
            [0.044117, 0.055406, 0.261568, 0.169705, 0.050023, 0.095065],
            [0.046572, 0.043708, 0.033750, 0.022529, 0.162810, 0.315138],
            [0.047246, 0.033829, 0.029265, 0.023071, 0.408157, 0.229749],
        ])

        
        self.theta= theta
        self.h = h 

        # Useful for simulating the proccess 
        self.hawkes_gamma_model = MVH()
        self.hawkes_gamma_model.set_params(mu = self.mu, A = self.a, theta = self.theta)

        # Record active states 
        self.active_states = active_states
        self.state_map = {j : i for i,j in enumerate(self.active_states )}
        self.num_states = len(self.active_states)

        # ----------- Basic Data handling
        self.i = 0 # Counts the number of states that have been successfully read (non idle)

        # Define two buffers 
        # short buffer: used for short features
        # long buffer: used for long features 
        self.input_buffer_window_short = input_buffer_window_short
        self.input_buffer_window_long  = input_buffer_window_long

        self.input_buffer_short = deque(maxlen=input_buffer_window_short) 
        self.input_buffer_long  = deque(maxlen=input_buffer_window_long) 
        self.input_hist = deque()
    
        # Reference indexs - not great
        self.time_idx =0 
        self.state_idx = 1
        self.price_off_open = 2
        self.bid_px_idx = 4
        self.ask_px_idx = 5
        self.bid_sz_idx = 6
        self.ask_sz_idx = 7
        self.mid_price_idx = 8

        # ----------- Hawkes variables and state managment 
        # Define hawkes inputs, just derived from the current buffers 
        self.t_c = deque() 
        self.t_start = None # actual time value to start from 

        # Dealing with states 
        self.current_state = np.zeros((self.num_states, self.num_states))
        self.state_up_to_date = False #boolean to determine if the state has been updated yet 
        self.state_hist = deque()

        # ---------- Residual and compensator managment
        # Compensator 
        self.dLambda_hist = deque() 
        self.dLambda_buffer = deque(maxlen=3) 

        # Residual and delta setup 
        self.residual_window = residual_window

        # used directly for computing compensator values 
        self.residual_buffer = [deque(maxlen=residual_window) for i in range(self.num_states)]
        self.residual_hist = [deque() for i in range(self.num_states)] # stores residual and time values
        [element.append(0.0) for element in self.residual_buffer]

        # Just used for storing the delta history 
        self.delta_hist = [deque() for i in range(self.num_states)]
        self.delta_buffer = [deque(maxlen=2) for i in range(self.num_states)]
        self.one_step_res = [deque() for i in range(self.num_states)]

        # ---------- Output feature managment 
        # Price features
        self.open_price = None 

        # Feature history 
        self.feature_hist = deque()

        # Order flow imbalance
        self.OFI_buffer_window_short  = OFI_buffer_window_short
        self.OFI_buffer_window_long = OFI_buffer_window_long
        self.OFI_buffer_short = deque(maxlen = OFI_buffer_window_short)
        self.OFI_buffer_long = deque(maxlen  = OFI_buffer_window_long)

        # Last time
        self.time_strings = deque() 

    def read_pd_raw(self, row_curr : pd.DataFrame):
        """
        Reads in rows from BBO -1s order book information, parses and updates all buffers and variables 
        """
        # Check if row is valid
        valid_ind =  row_curr[['ts_event', 'price', 'bid_px_00', 'ask_px_00', 'ts_recv', 'bid_sz_00', 'ask_sz_00' ]].isna().sum(axis=1)
        if (valid_ind != 0).any(): 
            return 

        # If row is valid compute mid prie 
        row_curr['mid_price'] = (row_curr['bid_px_00'] + row_curr['ask_px_00']) / 2
        row_curr_temp =  row_curr[['ts_recv', 'price', 'bid_px_00', 
                                   'ask_px_00', 'bid_sz_00', 'ask_sz_00', 
                                   'mid_price']].to_numpy()[0]
        
        self.time_strings.append(str(row_curr['ts_recv'].iloc[0]))
                
        # Final format for row_curr_arr (time_sec, state, price_off_open, price, bid_px, ask_px, bid_sz, ask_sz, mid_price) 

        # Allocate 0s want to include space for the 
        row_curr_arr = np.zeros(len(row_curr_temp)+2, dtype = float) # size 9 

        # Fill with numeric values 
        row_curr_arr[3:] = row_curr_temp[1:] # 3-10 filled with values

        # Convert to time since midnight 
        dt_seconds = np.datetime64(row_curr_temp[0], 's')       

        # Add second values, 0 filled 
        row_curr_arr[self.time_idx] = (dt_seconds.astype('datetime64[s]') - dt_seconds.astype('datetime64[D]'))/ np.timedelta64(1, 's')

        if self.i == 0: 
            self.open_price = row_curr_arr[self.mid_price_idx]
            row_curr_arr[self.state_idx] = -10
            row_curr_arr[2] = row_curr_arr[self.mid_price_idx] - self.open_price

            self.input_buffer_short.append(row_curr_arr)
            self.input_buffer_long.append(row_curr_arr)
            self.i += 1 
            return 

        # Add the price off open   
        row_curr_arr[2] = row_curr_arr[self.mid_price_idx] - self.open_price
        row_prev_arr = self.input_buffer_short[-1]

        # Compute states based on short buffer value 
        mid_prev = row_prev_arr[self.mid_price_idx]
        mid_curr = row_curr_arr[self.mid_price_idx]

        ask_sz_prev = row_prev_arr[self.ask_sz_idx]
        ask_sz_curr = row_curr_arr[self.ask_sz_idx]

        bid_sz_prev = row_prev_arr[self.bid_sz_idx]
        bid_sz_curr = row_curr_arr[self.bid_sz_idx]

        if mid_prev < mid_curr:
            # mid price increases
            row_curr_arr[self.state_idx] = 0  # MU

        elif mid_curr < mid_prev:
            # mid price decreases
            row_curr_arr[self.state_idx] = 1  # MD

        else:
            # mid price unchanged -> classify by top-of-book size changes
            if ask_sz_curr < ask_sz_prev:
                row_curr_arr[self.state_idx] = 2  # ADNM (ask down, no move)

            elif ask_sz_prev < ask_sz_curr:
                row_curr_arr[self.state_idx] = 3  # AUNM (ask up, no move)

            elif bid_sz_curr < bid_sz_prev:
                row_curr_arr[self.state_idx] = 4  # BDNM (bid down, no move)

            elif bid_sz_prev < bid_sz_curr:
                row_curr_arr[self.state_idx] = 5  # BUNM (bid up, no move)

            else:
                row_curr_arr[self.state_idx] = -10  # IDLE


        # Set start date if needed
        if self.t_start is None and row_curr_arr[self.state_idx] != -10: 
            # First non idle time 
            self.t_start = row_curr_arr[self.time_idx]
        elif row_curr_arr[self.state_idx] != -10: 
            self.main_update(row_curr_arr)

        # Update long buffer 
        self.input_buffer_short.append(row_curr_arr)
        self.input_buffer_long.append(row_curr_arr)
        self.input_hist.append(row_curr_arr)
        
        # Update i counter 
        self.i += 1

    def main_update(self, row_curr_arr): 
        '''
        Responsible for updating hawkes states, compensators, deltas, and buffers 
        '''
        # if t_start already set and state isnt idle
        # add the time since t_start and the state  - this is the result that will be use for the hawkes proccess directly 
        t_ = row_curr_arr[self.time_idx] - self.t_start 
        c_ = row_curr_arr[self.state_idx]
        self.t_c.append(np.array([t_, c_ ]))

        # Tell the rest of the program the state is now out of date 
        self.state_up_to_date = False 

        # Update the states
        self.update_states()

        # Update compensator increments 
        self.update_compensator_inc()

        # Update the residuals 
        self.update_residuals_delta()

    def update_states(self):
        # just a functin of t and c and the parameters 
        if self.state_up_to_date: 
            return  ""
        if len(self.t_c) < 2: 
            return ""
        
        t_cur, c_cur = self.t_c[-1]
        t_prev, c_prev = self.t_c[-2]

        c_cur = int(c_cur)

        dt = t_cur - t_prev
        if dt < 0 : 
            print('non montone')
        else:
            # Compute new state and update
            int_state_decay = np.exp(-self.theta * dt) 
            self.current_state = self.current_state * int_state_decay
            self.current_state[:, c_cur] = self.current_state[:, c_cur] +  1 
            
            # add to state history 
            self.state_hist.append(self.current_state.copy())
            self.state_up_to_date = True 

            #print("Update state successful")

            # This stores intensities AFTER the update 

    def update_features(self):
        """
        Outputs variables at current state 
        1. Hawkes intesities for each event
        2. Compensated intensties 
        3. Mid price movement off start 
        4. Derivative for mid price (with smoothing applied )
        5. Order-flow imbalance (signed volume) 
        6. Queue (book) imbalance (top of book)
        """

        if len(self.t_c) <= 2:
            return  
    
        if len(self.input_buffer_short) < 2:
            return

        t_cur, c_cur = self.t_c[-1]
        
        # -------- Intensities  
        lam = np.sum(self.current_state * self.theta  * self.a, axis = 1)  + self.mu
        lam_compensated = np.zeros(self.num_states)

        for i in range(self.num_states):
            if len(self.delta_buffer[i])  >= 1:
                lam_compensated[i] =  lam[i] *self.delta_buffer[i][-1]
            # else: 
            #     lam_compensated[i] =  lam[i]
        
        intensity_spread = lam[0] - lam[1]
        intensity_spread_compensated = lam_compensated[0] - lam_compensated[1]

        # ------- Hawkes predicted intensities 
        expected_arrivals_in_h = (np.sum(self.current_state  * self.a , axis = 1) * 
                                  (1- np.exp(-1*self.theta * self.h)) + 
                                  self.mu * self.h)
        
        expected_arrivals_in_h_comp = np.zeros(self.num_states)
        for i in range(self.num_states):
            if len(self.delta_buffer[i])  >= 1:
                expected_arrivals_in_h_comp[i] =  expected_arrivals_in_h[i] *self.delta_buffer[i][-1]

        if not self.hawkes_only_features: 
            # -------- Price off movement 
            price_off_open = self.input_buffer_short[-1][self.price_off_open]

            # --------  Mid price derivative + short term volatility 
            price_mov_derivative_s = np.nan  
            vol_s = np.nan 
            momentum_s = np.nan 

            if len(self.input_buffer_short ) >= self.input_buffer_window_short: 
                mid_prices_s = np.array(self.input_buffer_short)[:, self.mid_price_idx]
                
                # Price derivates 
                x_s = np.arange(self.input_buffer_window_short)
                price_mov_derivative_s, intercept = np.polyfit(x_s, mid_prices_s, 1)

                # Short term volatility 
                vol_s = np.std(np.diff(mid_prices_s))

                # momentum 
                window_m_s = min(5, self.input_buffer_window_short - 1)
                if window_m_s > 0: momentum_s = mid_prices_s[-1] - mid_prices_s[-1 - window_m_s]


            price_mov_derivative_l = np.nan  
            vol_l = np.nan 
            momentum_l = np.nan 

            if len(self.input_buffer_long ) >= self.input_buffer_window_long: 
                mid_prices_l = np.array(self.input_buffer_long)[:, self.mid_price_idx]
                
                # Price derivates 
                x_l = np.arange(self.input_buffer_window_long)
                price_mov_derivative_l, intercept = np.polyfit(x_l, mid_prices_l, 1)

                # Short term volatility 
                vol_l = np.std(np.diff(mid_prices_l))

                # momentum 
                momentum_l = mid_prices_l[-1] - mid_prices_l[0]

            # -------- Order flow imablance (OFI)
            OFI_inc = 0 
            current_arr = self.input_buffer_short[-1]
            prev_arr = self.input_buffer_short[-2] 

            if current_arr[self.bid_px_idx] > prev_arr[self.bid_px_idx]: OFI_inc += current_arr[self.bid_sz_idx]
            elif current_arr[self.bid_px_idx] < prev_arr[self.bid_px_idx]: OFI_inc  -= prev_arr[self.bid_sz_idx]

            if current_arr[self.ask_px_idx] < prev_arr[self.ask_px_idx]: OFI_inc -= prev_arr[self.ask_sz_idx]
            elif current_arr[self.ask_px_idx] > prev_arr[self.ask_px_idx]: OFI_inc += current_arr[self.ask_sz_idx] 
            
            # ---- store into BOTH buffers
            self.OFI_buffer_short.append(OFI_inc)
            self.OFI_buffer_long.append(OFI_inc)

            # ---- compute short cumulative
            OFI_cum_short = np.nan
            if len(self.OFI_buffer_short) >= self.OFI_buffer_window_short:
                OFI_cum_short = float(np.sum(self.OFI_buffer_short))

            # ---- compute long cumulative
            OFI_cum_long = np.nan
            if len(self.OFI_buffer_long) >= self.OFI_buffer_window_long:
                OFI_cum_long = float(np.sum(self.OFI_buffer_long))

            # -------- Queue imbalance (QI)
            bid_sz = current_arr[self.bid_sz_idx]
            ask_sz = current_arr[self.ask_sz_idx]
            QI = bid_sz / (bid_sz + ask_sz) if bid_sz + ask_sz > 0 else .5 

            # LQ ratio
            liq_ratio = bid_sz / max(ask_sz, 1e-9)
            liq_ratio = np.clip(liq_ratio,0, 100)

            # -------- Bid spread 
            spread = current_arr[self.ask_px_idx] - current_arr[self.bid_px_idx]

            # ------- Create and export feature stack 
            # (lam, lam_compensated, price_mov_derivative, OFI, QI, mid_price, price_off_open, t_cur )
            features = np.concatenate(
                (
                    lam,
                    lam_compensated,
                    expected_arrivals_in_h,
                    expected_arrivals_in_h_comp,
                    np.array([
                        intensity_spread, intensity_spread_compensated,
                        spread, liq_ratio,
                        OFI_inc, OFI_cum_short, OFI_cum_long,
                        QI, price_off_open,
                        price_mov_derivative_s, vol_s, momentum_s,
                        price_mov_derivative_l, vol_l, momentum_l,
                        t_cur, c_cur,
                        current_arr[self.mid_price_idx],
                        current_arr[self.bid_sz_idx], current_arr[self.bid_px_idx],
                        current_arr[self.ask_sz_idx], current_arr[self.ask_px_idx],
                    ]),
                )
            )

        else: 
            features = np.concatenate((lam, lam_compensated, expected_arrivals_in_h,  expected_arrivals_in_h_comp))

        self.feature_hist.append(features)

    def update_compensator_inc(self): 
        """
        This gives us the per interval delta Lambda 
        Or how much area under the intensity curve is added between events 
        """
        if len(self.state_hist) < 2: 
            return 

        # Only update if states are up to date 
        if self.state_up_to_date: 
            # Get state variable 
            s_plus_prev = self.state_hist[-2]

            # Get recent t values and one previous 
            t_cur, c_cur = self.t_c[-1]
            t_prev, c_prev = self.t_c[-2]

            dt = t_cur - t_prev

            if dt <= 0:
                print("non monotone")
                # Non-monotone times → better to bail than accumulate nonsense
                return 
            

            decay_factor = 1.0 - np.exp(-self.theta * dt )
            
            base_term = self.mu * dt                
            excite_term = (self.a * s_plus_prev).sum(axis=1)  * decay_factor

            dLambda = np.zeros((1,  self.num_states+ 1 ))[0]

            dLambda[0:self.num_states] = base_term + excite_term   
            dLambda[-1] = c_cur
            
            # Store in history (vector per interval)
            self.dLambda_hist.append(np.concatenate((dLambda, np.array([t_cur]))))
            self.dLambda_buffer.append(dLambda)

    def update_residuals_delta(self):
        # 1. guard
        if len(self.dLambda_buffer) < 2 :
            return

        # Get most recent dLambd value 
        dLambda = self.dLambda_buffer[-1]

        # Get most recent c value 
        t_cur, c_cur = self.t_c[-1]
        k = int(c_cur)

        # Update residuals for all states 
        for j in range(self.num_states):
            new_res = self.residual_buffer[j][-1] + dLambda[j]
            self.residual_buffer[j][-1] = new_res

        # Grab the resiudal for the state that just fired 
        state_k_residuals = np.array(self.residual_buffer[k])

        # Grab the most recent residual 
        raw_res = state_k_residuals[-1]
        
        # Want to now compute the most recent delta, and the one step error 

        # First check if we have a full window yet 
        if len(state_k_residuals) >= self.residual_window:

            # Compute the delta of the most recent window 
            mean_res = state_k_residuals.mean()
            if mean_res > 0:
                delta_k = 1.0 / mean_res
                self.delta_hist[k].append(np.array([delta_k, t_cur]))
                self.delta_buffer[k].append(delta_k)
                if len(self.delta_buffer[k]) > 1:
                    prev_delta = self.delta_buffer[k][-2]
                    comp_res = raw_res * prev_delta
                    self.one_step_res[k].append(np.array([comp_res, t_cur]))

            # ALWAYS do bookkeeping:
            self.residual_hist[k].append(np.array([raw_res, t_cur]))
            self.residual_buffer[k].append(0.0)

        # For the state that just fired, resent the cummulative count 
        self.residual_hist[k].append(np.array([raw_res, t_cur]))
        self.residual_buffer[k].append(0.0)
        

def quick_under_sample(df, target_col='dir', random_state=0):
    """
    Simple random undersampling for binary targets.
    Keeps min-class count from each class.
    """
    rng = np.random.default_rng(random_state)
    classes = df[target_col].unique()
    if len(classes) != 2:
        return df

    counts = df[target_col].value_counts()
    n_min = counts.min()

    keep_idx = []
    for c in classes:
        idx_c = df.index[df[target_col] == c].to_numpy()
        if len(idx_c) > n_min:
            keep_idx.extend(rng.choice(idx_c, size=n_min, replace=False))
        else:
            keep_idx.extend(idx_c)

    return df.loc[keep_idx].sample(frac=1, random_state=random_state).reset_index(drop=True)


def make_dir_labels(df, dir_indicator='5s_price_delta', epsilon=0.02):
    """
    Adds 'dir' column:
      1 if indicator > epsilon
     -1 if indicator < -epsilon
      0 otherwise
    """
    out = df.copy()
    out["dir"] = 0
    out.loc[out[dir_indicator] > epsilon, "dir"] = 1
    out.loc[out[dir_indicator] < -epsilon, "dir"] = -1
    return out

def hist_check_permutation(X_t, y_t, val): 
    clf = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.05,
        max_iter=200,
        random_state=0
    )
    clf.fit(X_t, y_t)

    perm = permutation_importance(
        clf, 
        val.drop(columns=["dir"]), 
        val["dir"].astype(int), 
        n_repeats=5,
        random_state=0,
        scoring="accuracy"
    )

    n_repeats = perm["importances"].shape[1]   # number of permutation repeats

    importances = pd.DataFrame({
        "feature": X_t.columns,
        "importance_mean": perm["importances_mean"],
        "importance_std": perm["importances_std"],
    })

    # standard error
    importances["SE"] = importances["importance_std"] / np.sqrt(n_repeats)

    # avoid divide-by-zero for constant importances
    importances["t_stat"] = importances["importance_mean"] / importances["SE"].replace(0, np.nan)

    # two-sided p-value
    importances["p_value"] = 2 * (1 - norm.cdf(np.abs(importances["t_stat"])))

    # significance at 95%
    importances["significant_99"] = importances["p_value"] < 0.01

    # Sort by mean importance
    importances = importances.sort_values("importance_mean", ascending=False)

    return importances



def build_datasets(df, cols_volatility, cols_direction, target_col="dir", random_state=0):
    """
    From df with 'dir':
      volatility dataset: dir in {0,1} (collapse -1 -> 1)
      direction dataset: dir in {-1,1} (drop zeros)
    """
    # volatility
    df_vol = df.loc[:, cols_volatility + [target_col]].copy()
    df_vol.loc[df_vol[target_col] == -1, target_col] = 1
    df_vol = df_vol.sample(frac=1, random_state=random_state).reset_index(drop=True)
    df_vol = quick_under_sample(df_vol, target_col, random_state=random_state)

    # direction
    df_dir = df.loc[:, cols_direction + [target_col]].copy()
    df_dir = df_dir[df_dir[target_col] != 0]
    df_dir = df_dir.sample(frac=1, random_state=random_state).reset_index(drop=True)

    return df_vol, df_dir


def train_hist_grad(df_t, df_v, target_col="dir", conf_cut=0.6, random_state=0):
    """
    Train HistGradientBoostingClassifier and return metrics dict:
      - full validation metrics
      - confident subset metrics (max proba >= conf_cut)
    """
    X_t = df_t.drop(columns=[target_col])
    y_t = df_t[target_col].astype(int)

    X_v = df_v.drop(columns=[target_col])
    y_v = df_v[target_col].astype(int)

    clf = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.05,
        max_iter=200,
        random_state=random_state
    )
    clf.fit(X_t, y_t)

    probs = clf.predict_proba(X_v)
    classes_ = clf.classes_
    y_pred = classes_[probs.argmax(axis=1)]

    # full metrics
    acc = accuracy_score(y_v, y_pred)
    prec, rec, f1, support = precision_recall_fscore_support(
        y_v, y_pred, labels=classes_, zero_division=0
    )

    # confident subset
    max_prob = probs.max(axis=1)
    mask_conf = max_prob >= conf_cut
    frac_kept = mask_conf.mean()

    if mask_conf.any():
        y_v_conf = y_v.to_numpy()[mask_conf]
        y_pred_conf = y_pred[mask_conf]
        acc_conf = accuracy_score(y_v_conf, y_pred_conf)

        prec_c, rec_c, f1_c, support_c = precision_recall_fscore_support(
            y_v_conf, y_pred_conf, labels=classes_, zero_division=0
        )
    else:
        acc_conf = np.nan
        prec_c = rec_c = f1_c = np.full(len(classes_), np.nan)
        support_c = np.full(len(classes_), 0)

    metrics = {
        "acc": acc,
        "acc_conf": acc_conf,
        "frac_conf_kept": frac_kept,
    }

    # per-class
    for i, c in enumerate(classes_):
        metrics[f"prec_{c}"] = prec[i]
        metrics[f"rec_{c}"]  = rec[i]
        metrics[f"f1_{c}"]   = f1[i]
        metrics[f"supp_{c}"] = support[i]

        metrics[f"prec_conf_{c}"] = prec_c[i]
        metrics[f"rec_conf_{c}"]  = rec_c[i]
        metrics[f"f1_conf_{c}"]   = f1_c[i]
        metrics[f"supp_conf_{c}"] = support_c[i]

    return metrics



def correlated_pairs(corr, threshold=0.3, abs_val=True):
    use_cols = corr.columns.tolist()
    pairs = []
    for i, col1 in enumerate(use_cols):
        for j, col2 in enumerate(use_cols):
            if j <= i:
                continue  # ensure each pair only once

            val = corr.loc[col1, col2]

            # threshold condition
            if abs_val:
                cond = abs(val) > threshold
            else:
                cond = val > threshold

            if cond:
                pairs.append((col1, col2, val))

    # Build dataframe
    result_df = pd.DataFrame(pairs, columns=['feature_1', 'feature_2', 'correlation'])
    result_df = result_df.sort_values('correlation', ascending=False).reset_index(drop=True)

    return result_df


def quantile_filter(x,y, a=.05): 
    x_low, x_high = x.quantile(a), x.quantile(1-a)
    y_low, y_high = y.quantile(a), y.quantile(1-a)

    mask = (x.between(x_low, x_high)) & (y.between(y_low, y_high))
    return x[mask],  y[mask] 

def bin_by_x(x,y): 
        
    df = pd.DataFrame({"x": x, "y": y})
    df = df.dropna()

    # 50 bins usually works well for microstructure features
    df["x_bin"] = pd.cut(df["x"], bins=50)

    grouped = df.groupby("x_bin")["y"].mean()

    x_t = [i.mid for i in grouped.index]

    return x_t, grouped 

def quantile_hist(vec, a=.05):
    q_low, q_high = vec.quantile([a, 1-a])
    vec_q = vec[vec.between(q_low, q_high)]
    return sns.histplot(vec_q, kde=False, bins=50, stat="density")

def predict_helper(df, model, classif = True): 
    features = model.feature_names_in_
    X = df[features]
    if classif: 
        return model.predict_proba(X)
    else: 
        return model.predict(X)
