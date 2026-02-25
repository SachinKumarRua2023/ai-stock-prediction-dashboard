"""
=============================================================================
PROFESSIONAL STOCK PREDICTION DASHBOARD - YAHOO FINANCE VERSION
=============================================================================
Features:
- Real-time neural network visualization with connection lines
- Feature box plots showing distribution statistics  
- Live price chart with color-coded trends
- Prediction vs Actual comparison chart
- Model performance metrics and hyperparameter display
- Data Source: Yahoo Finance (15min delayed)

Fixed: Box plot dimension compatibility, all charts fully functional
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from sklearn.preprocessing import StandardScaler
import warnings
import threading
import time
import queue
from datetime import datetime, timedelta
from collections import deque

warnings.filterwarnings('ignore')

# Try to import yfinance
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("⚠️  Run: pip install yfinance pandas")

# Custom colormap
ACTIVATION_CMAP = LinearSegmentedColormap.from_list('activation', 
    ['darkblue', 'blue', 'cyan', 'yellow', 'red'])

plt.style.use('dark_background')


# =============================================================================
# SECTION 1: YAHOO FINANCE DATA FETCHER
# =============================================================================

class YahooFinanceFetcher:
    """
    Fetches real stock data from Yahoo Finance (15min delayed)
    """
    def __init__(self, symbol="AAPL", interval="1m", lookback="5d"):
        self.symbol = symbol
        self.interval = interval
        self.lookback = lookback
        self.data_queue = queue.Queue(maxsize=1000)
        self.is_running = False
        self.thread = None
        
        # Feature explanations for dashboard
        self.feature_names = [
            "Price Return (%)",
            "Volume Change (%)",
            "RSI (0-100)",
            "MACD",
            "Bollinger Position",
            "High-Low Range (%)"
        ]
        
        self.feature_descriptions = {
            "Price Return (%)": "Current price vs previous close",
            "Volume Change (%)": "Change in trading volume",
            "RSI (0-100)": "Relative Strength Index (>70 overbought, <30 oversold)",
            "MACD": "Moving Average Convergence Divergence",
            "Bollinger Position": "Price position within Bollinger Bands (0=lower, 1=upper)",
            "High-Low Range (%)": "Daily volatility range"
        }
        
        # Current values for dashboard
        self.current_price = 0.0
        self.current_features = np.zeros(6)
        self.price_history = deque(maxlen=100)
        self.feature_history = deque(maxlen=100)
        
    def start(self):
        self.is_running = True
        self.thread = threading.Thread(target=self._fetch_loop, daemon=True)
        self.thread.start()
        print(f"📡 Connected to Yahoo Finance - Streaming {self.symbol}...")
        
    def stop(self):
        self.is_running = False
        
    def _fetch_loop(self):
        """Continuous data fetching with feature calculation"""
        while self.is_running:
            try:
                ticker = yf.Ticker(self.symbol)
                df = ticker.history(period=self.lookback, interval=self.interval)
                
                if len(df) < 30:
                    time.sleep(5)
                    continue
                
                # Process data
                features, targets, prices, timestamps = self._process_data(df)
                
                # Update current values (latest)
                if len(features) > 0:
                    self.current_price = prices[-1]
                    self.current_features = features[-1]
                    self.price_history.append(prices[-1])
                    self.feature_history.append(features[-1])
                
                # Add to queue
                for i in range(len(features)):
                    if not np.any(np.isnan(features[i])):
                        item = {
                            'features': features[i],
                            'target': targets[i],
                            'price': prices[i],
                            'timestamp': timestamps[i],
                            'feature_names': self.feature_names,
                            'symbol': self.symbol
                        }
                        if self.data_queue.full():
                            try:
                                self.data_queue.get_nowait()
                            except:
                                pass
                        self.data_queue.put(item)
                
                time.sleep(10)  # Respect rate limits
                
            except Exception as e:
                print(f"⚠️  Fetch error: {e}")
                time.sleep(30)
                
    def _process_data(self, df):
        """Calculate 6 technical indicators"""
        close = df['Close'].values
        high = df['High'].values
        low = df['Low'].values
        volume = df['Volume'].values
        
        features_list = []
        targets_list = []
        prices_list = []
        timestamps_list = []
        
        for i in range(20, len(df) - 5):
            # 1. Price Return (%)
            ret = (close[i] - close[i-1]) / (close[i-1] + 1e-8) * 100
            
            # 2. Volume Change (%)
            vol_chg = (volume[i] - volume[i-1]) / (volume[i-1] + 1e-8) * 100
            
            # 3. RSI
            rsi = self._rsi(close[max(0, i-14):i+1])
            
            # 4. MACD
            macd = self._macd(close[max(0, i-26):i+1])
            
            # 5. Bollinger Band Position
            bb = self._bollinger(close[max(0, i-20):i+1])
            
            # 6. High-Low Range (%)
            hl_range = (high[i] - low[i]) / (close[i] + 1e-8) * 100
            
            feat = np.array([ret, vol_chg, rsi, macd, bb, hl_range])
            feat = np.clip(feat, -100, 100)
            
            # Target: Price up in next 5 periods?
            target = 1 if close[i+5] > close[i] else 0
            
            features_list.append(feat)
            targets_list.append(target)
            prices_list.append(close[i])
            timestamps_list.append(df.index[i])
            
        return (np.array(features_list), 
                np.array(targets_list).reshape(-1, 1),
                np.array(prices_list),
                timestamps_list)
    
    def _rsi(self, prices, period=14):
        if len(prices) < 2:
            return 50.0
        deltas = np.diff(prices)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        avg_gain = np.mean(gains) if len(gains) > 0 else 0
        avg_loss = np.mean(losses) if len(losses) > 0 else 0.001
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))
    
    def _macd(self, prices, fast=12, slow=26):
        if len(prices) < slow:
            return 0.0
        ema_fast = np.mean(prices[-fast:])
        ema_slow = np.mean(prices[-slow:])
        return ema_fast - ema_slow
    
    def _bollinger(self, prices, period=20):
        if len(prices) < 2:
            return 0.5
        sma = np.mean(prices)
        std = np.std(prices) + 1e-8
        upper = sma + 2 * std
        lower = sma - 2 * std
        if upper == lower:
            return 0.5
        pos = (prices[-1] - lower) / (upper - lower)
        return np.clip(pos, 0, 1)
    
    def get_batch(self, n=32):
        samples = []
        while len(samples) < n and not self.data_queue.empty():
            try:
                samples.append(self.data_queue.get_nowait())
            except:
                break
        return samples
    
    def get_latest_stats(self):
        """Get current price and features for dashboard"""
        return {
            'price': self.current_price,
            'features': self.current_features,
            'feature_names': self.feature_names,
            'descriptions': self.feature_descriptions,
            'price_history': list(self.price_history),
            'feature_history': list(self.feature_history)
        }


# =============================================================================
# SECTION 2: NEURAL NETWORK COMPONENTS
# =============================================================================

class Layer:
    def __init__(self, input_size, output_size, activation='relu', name="Layer"):
        self.name = name
        self.input_size = input_size
        self.output_size = output_size
        self.activation_type = activation
        
        # He/Xavier initialization
        if activation == 'relu':
            scale = np.sqrt(2.0 / input_size)
            self.activation_fn = lambda z: np.maximum(0, z)
            self.activation_deriv = lambda z: (z > 0).astype(float)
        else:
            scale = np.sqrt(1.0 / input_size)
            self.activation_fn = lambda z: 1 / (1 + np.exp(-np.clip(z, -500, 500)))
            self.activation_deriv = lambda z: self.activation_fn(z) * (1 - self.activation_fn(z))
        
        self.weights = np.random.randn(input_size, output_size) * scale
        self.biases = np.zeros((1, output_size))
        
        # Adam optimizer parameters
        self.m_dw = np.zeros_like(self.weights)
        self.v_dw = np.zeros_like(self.weights)
        self.m_db = np.zeros_like(self.biases)
        self.v_db = np.zeros_like(self.biases)
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.t = 0
        
        self.last_input = None
        self.last_z = None
        self.last_a = None
        self.last_dw = None
        self.last_db = None
        self.activation_history = []
        self.gradient_history = []
        
    def forward(self, X):
        if np.any(np.isnan(X)):
            X = np.nan_to_num(X, nan=0.0)
        self.last_input = X.copy()
        self.last_z = np.dot(X, self.weights) + self.biases
        self.last_z = np.clip(self.last_z, -50, 50)
        self.last_a = self.activation_fn(self.last_z)
        self.activation_history.append({
            'mean': float(np.mean(self.last_a)),
            'std': float(np.std(self.last_a))
        })
        return self.last_a
    
    def backward(self, da, learning_rate):
        m = self.last_input.shape[0]
        dz = da * self.activation_deriv(self.last_z)
        dw = np.dot(self.last_input.T, dz) / m
        db = np.sum(dz, axis=0, keepdims=True) / m
        
        grad_norm = np.sqrt(np.sum(dw ** 2))
        if grad_norm > 5.0:
            dw = dw * (5.0 / grad_norm)
            db = db * (5.0 / grad_norm)
        
        self.gradient_history.append({'norm': float(grad_norm)})
        da_prev = np.dot(dz, self.weights.T)
        self.last_dw = dw
        self.last_db = db
        return np.clip(da_prev, -10, 10)
    
    def update_adam(self, learning_rate):
        if self.last_dw is None or np.any(np.isnan(self.last_dw)):
            return False
        
        self.t += 1
        self.m_dw = self.beta1 * self.m_dw + (1 - self.beta1) * self.last_dw
        self.m_db = self.beta1 * self.m_db + (1 - self.beta1) * self.last_db
        self.v_dw = self.beta2 * self.v_dw + (1 - self.beta2) * (self.last_dw ** 2)
        self.v_db = self.beta2 * self.v_db + (1 - self.beta2) * (self.last_db ** 2)
        
        m_dw_corr = self.m_dw / (1 - self.beta1 ** self.t)
        m_db_corr = self.m_db / (1 - self.beta1 ** self.t)
        v_dw_corr = self.v_dw / (1 - self.beta2 ** self.t)
        v_db_corr = self.v_db / (1 - self.beta2 ** self.t)
        
        self.weights -= learning_rate * m_dw_corr / (np.sqrt(v_dw_corr) + self.epsilon)
        self.biases -= learning_rate * m_db_corr / (np.sqrt(v_db_corr) + self.epsilon)
        return True


# =============================================================================
# SECTION 3: MAIN DASHBOARD CLASS
# =============================================================================

class StockPredictionDashboard:
    def __init__(self, architecture, learning_rate=0.001):
        self.layers = []
        self.learning_rate = learning_rate
        self.iteration = 0
        self.total_samples = 0
        self.correct_predictions = 0
        self.total_predictions = 0
        
        # HYPERPARAMETERS (Tunable)
        self.hyperparams = {
            'learning_rate': learning_rate,
            'batch_size': 16,
            'architecture': architecture,
            'dropout_rate': 0.0,
            'l2_lambda': 0.0,
            'optimizer': 'Adam',
            'beta1': 0.9,
            'beta2': 0.999
        }
        
        for i, (inp, out, act, name) in enumerate(architecture):
            self.layers.append(Layer(inp, out, act, f"{name}_{i}"))
        
        # History tracking
        self.history = {
            'loss': [], 'accuracy': [], 'iterations': [],
            'predictions': [], 'actuals': [], 'prices': [],
            'confidences': [], 'correct': [],
            'features_history': []
        }
        
        # Performance metrics
        self.win_rate = 0.0
        self.avg_confidence = 0.5
        
        print(f"\n{'='*80}")
        print("  🧠 DEEP LEARNING STOCK PREDICTOR - PROFESSIONAL DASHBOARD")
        print(f"{'='*80}")
        print(f"  Architecture: 6 Features → 64 → 32 → 16 → 1 (UP/DOWN)")
        print(f"  Total Parameters: {sum(l.weights.size + l.biases.size for l in self.layers):,}")
        print(f"  Optimizer: Adam (Adaptive Moment Estimation)")
        print(f"  Loss Function: Binary Cross-Entropy")
        print(f"  Data Source: Yahoo Finance (Real Market Data - 15min delayed)")
        print(f"\n  🔧 HYPERPARAMETERS (Tunable):")
        print(f"     Learning Rate: {self.hyperparams['learning_rate']}")
        print(f"     Batch Size: {self.hyperparams['batch_size']}")
        print(f"     Architecture: {architecture}")
        print(f"{'='*80}\n")
    
    def forward(self, X):
        current = X
        for layer in self.layers:
            current = layer.forward(current)
        return current
    
    def compute_loss(self, y_pred, y_true):
        """Binary Cross-Entropy"""
        y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    
    def backward(self, X, y):
        y_pred = self.layers[-1].last_a
        da = -(y / y_pred - (1 - y) / (1 - y_pred))
        da = np.clip(da, -10, 10)
        for i in range(len(self.layers) - 1, -1, -1):
            da = self.layers[i].backward(da, self.learning_rate)
    
    def update(self):
        for layer in self.layers:
            layer.update_adam(self.learning_rate)
    
    def predict(self, X):
        probs = self.forward(X)
        return (probs > 0.5).astype(int), probs
    
    def train_dashboard(self, fetcher, batch_size=16):
        """
        Main training loop with professional dashboard
        """
        print("🚀 Initializing Professional Trading Dashboard...")
        print("   Press Ctrl+C to stop\n")
        fetcher.start()
        time.sleep(3)
        
        # Setup figure
        fig = plt.figure(figsize=(26, 18))
        fig.patch.set_facecolor('#0a0a0a')
        fig.suptitle(f'📊 AI STOCK PREDICTION DASHBOARD - {fetcher.symbol}', 
                    fontsize=20, color='white', fontweight='bold', y=0.98)
        
        # Grid layout
        gs = fig.add_gridspec(3, 3, height_ratios=[1.2, 1.2, 1], 
                             width_ratios=[1.5, 1.2, 1.2], hspace=0.35, wspace=0.3)
        
        # Subplots
        ax_network = fig.add_subplot(gs[0:2, 0])
        ax_boxplot = fig.add_subplot(gs[0, 1])
        ax_price_live = fig.add_subplot(gs[0, 2])
        ax_prediction_chart = fig.add_subplot(gs[1, 1])
        ax_stats = fig.add_subplot(gs[1, 2])
        ax_charts = fig.add_subplot(gs[2, :])
        
        # Style axes
        for ax in [ax_boxplot, ax_price_live, ax_prediction_chart, ax_stats, ax_charts]:
            ax.set_facecolor('#1a1a2e')
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_color('white')
        
        ax_network.set_facecolor('#0a0a0a')
        ax_network.set_xlim(0, 100)
        ax_network.set_ylim(0, 100)
        ax_network.axis('off')
        
        plt.ion()
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        
        try:
            while True:
                # Get batch
                batch = fetcher.get_batch(batch_size)
                if len(batch) < 5:
                    time.sleep(0.05)
                    continue
                
                X = np.array([b['features'] for b in batch])
                y = np.array([b['target'] for b in batch]).reshape(-1, 1)
                
                # Store features for box plot
                self.history['features_history'].extend(X.tolist())
                if len(self.history['features_history']) > 500:
                    self.history['features_history'] = self.history['features_history'][-500:]
                
                # Normalize
                if self.total_samples > 100:
                    X = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-8)
                
                # Train step
                output = self.forward(X)
                loss = self.compute_loss(output, y)
                
                if not np.isnan(loss):
                    self.backward(X, y)
                    self.update()
                    
                    preds, probs = self.predict(X)
                    acc = np.mean(preds == y)
                    
                    # Update history
                    self.history['loss'].append(loss)
                    self.history['accuracy'].append(acc)
                    self.history['iterations'].append(self.iteration)
                    
                    for i, b in enumerate(batch):
                        pred = preds[i][0]
                        actual = y[i][0]
                        confidence = probs[i][0] if pred == 1 else 1 - probs[i][0]
                        
                        self.history['predictions'].append(pred)
                        self.history['actuals'].append(actual)
                        self.history['prices'].append(b['price'])
                        self.history['confidences'].append(confidence)
                        self.history['correct'].append(1 if pred == actual else 0)
                        
                        self.total_predictions += 1
                        if pred == actual:
                            self.correct_predictions += 1
                    
                    self.total_samples += len(batch)
                    self.win_rate = self.correct_predictions / max(1, self.total_predictions)
                    self.avg_confidence = np.mean(self.history['confidences'][-50:]) if self.history['confidences'] else 0.5
                
                # Update dashboard
                if self.iteration % 1 == 0:
                    self._update_dashboard(
                        fig, ax_network, ax_boxplot, ax_price_live, 
                        ax_prediction_chart, ax_stats, ax_charts, fetcher
                    )
                
                if self.iteration % 100 == 0:
                    print(f"Iter {self.iteration:5d} | Loss: {loss:.4f} | "
                          f"Win Rate: {self.win_rate:.2%} | "
                          f"Confidence: {self.avg_confidence:.2%} | "
                          f"Samples: {self.total_samples:,}")
                
                self.iteration += 1
                
        except KeyboardInterrupt:
            print("\n🛑 Dashboard stopped by user")
        finally:
            fetcher.stop()
            plt.ioff()
            
        return self.history
    
    def _update_dashboard(self, fig, ax_net, ax_box, ax_price_live, ax_pred_chart, 
                         ax_stats, ax_charts, fetcher):
        """Update all dashboard components"""
        
        stats = fetcher.get_latest_stats()
        current_price = stats['price']
        features = stats['features']
        feature_names = stats['feature_names']
        descriptions = stats['descriptions']
        
        # ==================== NEURAL NETWORK ====================
        ax_net.clear()
        ax_net.set_facecolor('#0a0a0a')
        ax_net.set_xlim(0, 100)
        ax_net.set_ylim(0, 100)
        ax_net.axis('off')
        
        ax_net.text(50, 98, f'🧠 NEURAL NETWORK ARCHITECTURE', 
                   ha='center', va='top', fontsize=14, color='#00ff88', fontweight='bold')
        ax_net.text(50, 94, f'Iteration: {self.iteration:,} | Samples: {self.total_samples:,}', 
                   ha='center', va='top', fontsize=10, color='white')
        
        layer_x = [8, 28, 48, 68, 88]
        max_display = 6
        neuron_positions = []
        
        for layer_idx, (layer, x_pos) in enumerate(zip(self.layers, layer_x)):
            positions = []
            n_show = min(layer.output_size, max_display)
            y_positions = np.linspace(25, 75, n_show) if n_show > 1 else [50]
            
            for neuron_idx, y_pos in enumerate(y_positions):
                color_val = 0.5
                if layer.last_a is not None and neuron_idx < layer.last_a.shape[1]:
                    act = np.mean(layer.last_a[:, neuron_idx])
                    color_val = float(np.clip(act, 0, 1))
                
                color = ACTIVATION_CMAP(color_val)
                alpha = 0.6 + 0.4 * color_val
                
                circle = Circle((x_pos, y_pos), 3.5, facecolor=color, 
                              edgecolor='white', linewidth=2, alpha=alpha, zorder=5)
                ax_net.add_patch(circle)
                
                if n_show <= 6:
                    text_color = 'white' if color_val < 0.5 else 'black'
                    ax_net.text(x_pos, y_pos, str(neuron_idx), 
                               ha='center', va='center', fontsize=7, 
                               color=text_color, fontweight='bold', zorder=6)
                
                positions.append((x_pos, y_pos, neuron_idx))
            
            label = f'{layer.activation_type.upper()}\n({layer.output_size})'
            ax_net.text(x_pos, 15, label, ha='center', va='top', 
                       fontsize=8, color='yellow', fontweight='bold')
            
            if layer_idx == 0:
                ax_net.text(x_pos, 10, 'INPUT\n(6 Features)', ha='center', va='top', 
                           fontsize=7, color='cyan')
            elif layer_idx == len(self.layers) - 1:
                ax_net.text(x_pos, 10, 'OUTPUT\n(UP/DOWN)', ha='center', va='top', 
                           fontsize=7, color='red')
            
            neuron_positions.append(positions)
        
        # Draw connections
        for l in range(len(neuron_positions) - 1):
            for i, (x1, y1, idx1) in enumerate(neuron_positions[l]):
                for j, (x2, y2, idx2) in enumerate(neuron_positions[l+1]):
                    if idx1 < self.layers[l].weights.shape[0] and \
                       idx2 < self.layers[l].weights.shape[1]:
                        w = self.layers[l].weights[idx1, idx2]
                        color = '#00ff88' if w > 0 else '#ff0044'
                        alpha = min(abs(w) * 1.5, 0.6)
                        width = max(abs(w) * 1.5, 0.3)
                        line = Line2D([x1 + 3.5, x2 - 3.5], [y1, y2], 
                                    color=color, alpha=alpha, linewidth=width, zorder=1)
                        ax_net.add_line(line)
        
        ax_net.text(5, 5, 'Green=Positive Weight  Red=Negative Weight', 
                   fontsize=8, color='white')
        
        # ==================== BOX PLOT (FIXED) ====================
        ax_box.clear()
        ax_box.set_facecolor('#1a1a2e')
        ax_box.set_title('📊 FEATURE DISTRIBUTION (Box Plot)', color='#00ff88', 
                        fontweight='bold', fontsize=11)
        
        if len(self.history['features_history']) > 20:
            feature_data = np.array(self.history['features_history'][-200:])
            feature_data_clipped = np.clip(feature_data, -50, 50)
            
            # FIXED: Transpose data so each column is a feature
            # boxplot expects list of arrays, one per feature
            feature_data_for_plot = [feature_data_clipped[:, i] for i in range(6)]
            
            bp = ax_box.boxplot(feature_data_for_plot, 
                               labels=['Ret', 'Vol', 'RSI', 'MACD', 'BB', 'HL'], 
                               patch_artist=True, notch=True)
            
            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57', '#FF9FF3']
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            for element in ['whiskers', 'fliers', 'means', 'medians', 'caps']:
                plt.setp(bp[element], color='white')
            
            ax_box.set_ylabel('Value (clipped ±50)', color='white')
            ax_box.tick_params(colors='white', labelsize=8)
            ax_box.grid(True, alpha=0.2, axis='y')
            
            legend_text = "Ret=Return, Vol=Volume, RSI=RSI, MACD=MACD, BB=Bollinger, HL=High-Low"
            ax_box.text(0.5, -0.15, legend_text, transform=ax_box.transAxes, 
                       ha='center', fontsize=7, color='gray')
        
        # ==================== LIVE PRICE (FIXED - SHOWS ACTUAL ZIG-ZAG MOVEMENT) ====================
        ax_price_live.clear()
        ax_price_live.set_facecolor('#1a1a2e')
        
        # Get price history - this contains actual prices from processed data
        price_history = list(stats['price_history'])
        
        if len(price_history) > 1:
            # Use all available prices, show last 60 for visibility
            max_display = 60
            if len(price_history) > max_display:
                display_prices = price_history[-max_display:]
            else:
                display_prices = price_history
            
            x_vals = np.arange(len(display_prices))
            
            # Calculate dynamic y-axis to show movement clearly
            min_price = min(display_prices)
            max_price = max(display_prices)
            price_range = max_price - min_price
            
            # If prices are too close together, expand the view artificially
            if price_range < 0.1:
                # Create artificial spread based on typical stock volatility
                center_price = (min_price + max_price) / 2
                min_display = center_price - 0.5
                max_display = center_price + 0.5
            else:
                # Add 10% padding
                min_display = min_price - (price_range * 0.1)
                max_display = max_price + (price_range * 0.1)
            
            ax_price_live.set_ylim(min_display, max_display)
            ax_price_live.set_xlim(0, len(display_prices) - 1)
            
            # Plot each segment with color based on direction (creates zig-zag)
            for i in range(len(display_prices) - 1):
                if display_prices[i+1] > display_prices[i]:
                    color = '#00ff88'  # Bright green for up
                    linewidth = 2.5
                elif display_prices[i+1] < display_prices[i]:
                    color = '#ff0044'  # Bright red for down
                    linewidth = 2.5
                else:
                    color = '#ffff00'  # Yellow for flat
                    linewidth = 2
                
                ax_price_live.plot([x_vals[i], x_vals[i+1]], 
                                  [display_prices[i], display_prices[i+1]], 
                                  color=color, linewidth=linewidth, alpha=0.9)
            
            # Add markers at data points for visibility
            ax_price_live.scatter(x_vals, display_prices, c='white', s=15, 
                                 zorder=5, alpha=0.6, edgecolors='none')
            
            # Fill area under curve
            ax_price_live.fill_between(x_vals, display_prices, min_display, 
                                      alpha=0.15, color='cyan')
            
            # Current price reference line
            current_p = display_prices[-1]
            ax_price_live.axhline(y=current_p, color='yellow', 
                                 linestyle='--', alpha=0.3, linewidth=1)
            
            # Calculate change from first visible point
            change = display_prices[-1] - display_prices[0]
            change_pct = (change / display_prices[0]) * 100 if display_prices[0] != 0 else 0
            color = '#00ff88' if change >= 0 else '#ff0044'
            symbol = '▲' if change >= 0 else '▼'
            
            # Show change at top
            ax_price_live.text(0.02, 0.95, 
                              f'{symbol} ${abs(change):.2f} ({change_pct:+.2f}%)', 
                              transform=ax_price_live.transAxes, 
                              ha='left', va='top',
                              fontsize=11, color=color, fontweight='bold',
                              bbox=dict(boxstyle='round,pad=0.4', 
                                       facecolor='#0a0a0a', 
                                       edgecolor=color,
                                       linewidth=2))
            
            # Big current price at bottom right
            ax_price_live.text(0.98, 0.05, f'${current_p:.2f}', 
                              transform=ax_price_live.transAxes, 
                              ha='right', va='bottom',
                              fontsize=16, color='white', fontweight='bold',
                              bbox=dict(boxstyle='round,pad=0.4', 
                                       facecolor='#1a1a3e', 
                                       edgecolor='#00ff88',
                                       linewidth=2))
        else:
            # Not enough data
            current_p = current_price
        
        # Title
        ax_price_live.set_title(f'💰 LIVE PRICE: ${current_price:.2f}', 
                               color='#ffd700', fontweight='bold', fontsize=13)
        ax_price_live.set_ylabel('USD ($)', color='white', fontsize=10)
        ax_price_live.tick_params(colors='white', labelsize=8)
        ax_price_live.grid(True, alpha=0.3, linestyle='--', color='gray')
        # ==================== PREDICTION CHART ====================
        ax_pred_chart.clear()
        ax_pred_chart.set_facecolor('#1a1a2e')
        ax_pred_chart.set_title('🔮 PREDICTION vs ACTUAL TREND', color='#00ff88', 
                               fontweight='bold', fontsize=11)
        
        if len(self.history['prices']) > 20 and len(self.history['predictions']) > 20:
            n_show = min(50, len(self.history['prices']))
            prices = np.array(self.history['prices'][-n_show:])
            predictions = np.array(self.history['predictions'][-n_show:])
            
            prices_norm = (prices - np.min(prices)) / (np.max(prices) - np.min(prices) + 1e-8)
            
            predicted_trend = []
            for i, pred in enumerate(predictions):
                if i == 0:
                    predicted_trend.append(prices_norm[i])
                else:
                    movement = 0.02 if pred == 1 else -0.02
                    new_val = predicted_trend[-1] + movement
                    predicted_trend.append(np.clip(new_val, 0, 1))
            
            x_axis = range(len(prices_norm))
            
            ax_pred_chart.plot(x_axis, prices_norm, 'cyan', linewidth=2.5, 
                              label='Actual Price', alpha=0.9, marker='o', markersize=4)
            ax_pred_chart.plot(x_axis, predicted_trend, 'yellow', linewidth=2.5, 
                              label='Predicted Direction', alpha=0.9, linestyle='--')
            
            for i in range(len(x_axis)):
                if i < len(self.history['correct'][-n_show:]):
                    is_correct = self.history['correct'][-n_show:][i]
                    color = 'lime' if is_correct else 'red'
                    ax_pred_chart.scatter(x_axis[i], prices_norm[i], 
                                         c=color, s=50, alpha=0.6, zorder=5)
            
            ax_pred_chart.set_ylabel('Normalized Price (0-1)', color='white')
            ax_pred_chart.legend(loc='upper left', facecolor='black', edgecolor='white')
            ax_pred_chart.grid(True, alpha=0.2)
            ax_pred_chart.tick_params(colors='white')
            
            recent_acc = np.mean(self.history['correct'][-20:]) * 100 if len(self.history['correct']) > 20 else 0
            
            ax_pred_chart.text(0.02, 0.02, f'✅ Recent Accuracy: {recent_acc:.1f}%', 
                              transform=ax_pred_chart.transAxes, 
                              ha='left', va='bottom',
                              fontsize=11, color='lime', fontweight='bold',
                              bbox=dict(boxstyle='round,pad=0.5', 
                                       facecolor='#0a0a0a', 
                                       edgecolor='lime',
                                       linewidth=2,
                                       alpha=0.9))
        
        plt.pause(0.001)
        
        # ==================== STATISTICS ====================
        ax_stats.clear()
        ax_stats.set_facecolor('#1a1a2e')
        ax_stats.set_xlim(0, 1)
        ax_stats.set_ylim(0, 1)
        ax_stats.axis('off')
        ax_stats.set_title('📈 MODEL PERFORMANCE', color='#00ff88', 
                          fontweight='bold', fontsize=12)
        
        metrics = [
            ("Total Predictions:", f"{self.total_predictions:,}"),
            ("Win Rate:", f"{self.win_rate*100:.2f}%"),
            ("Avg Confidence:", f"{self.avg_confidence*100:.1f}%"),
            ("Current Loss:", f"{self.history['loss'][-1]:.4f}" if self.history['loss'] else "N/A"),
            ("Training Iter:", f"{self.iteration:,}"),
        ]
        
        y_pos = 0.88
        for label, value in metrics:
            ax_stats.text(0.1, y_pos, label, fontsize=10, color='white')
            color = 'lime' if 'Win Rate' in label and self.win_rate > 0.55 else 'yellow' if 'Win Rate' in label else 'cyan'
            ax_stats.text(0.6, y_pos, value, fontsize=10, color=color, fontweight='bold')
            y_pos -= 0.13
        
        ax_stats.text(0.5, 0.25, '🔧 HYPERPARAMETERS', ha='center', fontsize=9, 
                     color='#00ff88', fontweight='bold')
        ax_stats.text(0.5, 0.18, f'LR: {self.hyperparams["learning_rate"]} | '
                                f'Batch: {self.hyperparams["batch_size"]} | '
                                f'Opt: {self.hyperparams["optimizer"]}', 
                     ha='center', fontsize=8, color='white')
        ax_stats.text(0.5, 0.10, 'Tune: learning_rate, batch_size, architecture', 
                     ha='center', fontsize=7, color='gray', style='italic')
        ax_stats.text(0.5, 0.03, 'Data: Yahoo Finance (15min delayed)', 
                     ha='center', fontsize=8, color='cyan')
        
        # ==================== BOTTOM CHARTS ====================
        ax_charts.clear()
        ax_charts.set_facecolor('#1a1a2e')
        ax_charts.set_title('📊 MODEL PERFORMANCE OVER TIME', color='white', fontweight='bold', fontsize=12)
        ax_charts.set_xlabel('Training Iteration', color='white')
        ax_charts.set_ylabel('Loss / Accuracy', color='white')
        ax_charts.tick_params(colors='white')
        ax_charts.grid(True, alpha=0.2)
        
        if len(self.history['loss']) > 0:
            n_points = min(len(self.history['iterations']), 
                          len(self.history['loss']), 
                          len(self.history['accuracy']),
                          len(self.history['prices']))
            
            iters = self.history['iterations'][-n_points:]
            losses = self.history['loss'][-n_points:]
            accs = [a*100 for a in self.history['accuracy'][-n_points:]]
            prices = self.history['prices'][-n_points:]
            
            max_show = 100
            if n_points > max_show:
                iters = iters[-max_show:]
                losses = losses[-max_show:]
                accs = accs[-max_show:]
                prices = prices[-max_show:]
            
            # Plot Loss and Accuracy
            line1 = ax_charts.plot(iters, losses, 'cyan', linewidth=2.5, label='Loss (BCE)', alpha=0.9)
            line2 = ax_charts.plot(iters, accs, 'lime', linewidth=2.5, label='Accuracy %', alpha=0.9)
            
            # Create price axis
            if not hasattr(ax_charts, '_price_twin'):
                ax_charts._price_twin = ax_charts.twinx()
                ax_charts._price_twin.set_ylabel('Price ($)', color='white')
                ax_charts._price_twin.tick_params(colors='white')
            
            ax_price_twin = ax_charts._price_twin
            ax_price_twin.clear()
            ax_price_twin.set_ylabel('Price ($)', color='white')
            ax_price_twin.tick_params(colors='white')
            
            line3 = ax_price_twin.plot(iters, prices, 'white', linewidth=2, label='Price', alpha=0.8, linestyle='--')
            
            # Current annotations
            latest_iter = iters[-1]
            latest_loss = losses[-1]
            latest_acc = accs[-1]
            latest_price = prices[-1]
            
            ax_charts.axvline(x=latest_iter, color='yellow', linestyle='--', alpha=0.4, linewidth=1.5)
            
            annot_text = (f"📍 LIVE METRICS\n"
                         f"Iter: {latest_iter}\n"
                         f"Price: ${latest_price:.2f}\n"
                         f"Loss: {latest_loss:.4f}\n"
                         f"Acc: {latest_acc:.1f}%")
            
            ax_charts.text(0.97, 0.95, annot_text,
                          transform=ax_charts.transAxes,
                          ha='right', va='top',
                          fontsize=11, color='white',
                          family='monospace',
                          bbox=dict(boxstyle='round,pad=0.6', 
                                   facecolor='#1a1a3e', 
                                   edgecolor='cyan',
                                   linewidth=2.5,
                                   alpha=0.95))
            
            ax_charts.scatter([latest_iter], [latest_loss], color='cyan', s=150, 
                             zorder=5, edgecolors='white', linewidth=2.5, marker='o')
            ax_charts.scatter([latest_iter], [latest_acc], color='lime', s=150, 
                             zorder=5, edgecolors='white', linewidth=2.5, marker='s')
            ax_price_twin.scatter([latest_iter], [latest_price], color='white', s=150, 
                                 zorder=5, edgecolors='yellow', linewidth=2.5, marker='^')
            
            lines = line1 + line2 + line3
            labels = [l.get_label() for l in lines]
            ax_charts.legend(lines, labels, loc='upper left', 
                           facecolor='black', edgecolor='white', fontsize=10)
            
            ax_charts.set_ylim(-5, 105)
        
        plt.pause(0.001)


# =============================================================================
# SECTION 4: MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print(f"\n{'#'*80}")
    print("#" + " "*20 + "PROFESSIONAL AI TRADING DASHBOARD - YAHOO FINANCE" + " "*21 + "#")
    print(f"{'#'*80}")
    
    if not YFINANCE_AVAILABLE:
        print("❌ Please install: pip install yfinance pandas")
        exit(1)
    
    # Configuration
    SYMBOL = "AAPL"  # Change to any stock: TSLA, MSFT, BTC-USD, ^GSPC, etc.
    
    print(f"\n📊 Dashboard Configuration:")
    print(f"   Stock Symbol: {SYMBOL}")
    print(f"   Data Source: Yahoo Finance (Real Market Data - 15min delayed)")
    print(f"   Prediction Type: Binary Classification (UP/DOWN)")
    print(f"   Features: 6 Technical Indicators")
    print(f"\n💡 What you'll see:")
    print(f"   1. Neural Network: Live visualization with connection lines")
    print(f"   2. Box Plot: Feature distribution statistics")
    print(f"   3. Live Price: Real-time price with trend colors")
    print(f"   4. Prediction Chart: Model prediction vs actual price")
    print(f"   5. Performance: Win rate, confidence, hyperparameters")
    print(f"\n⚠️  Press Ctrl+C to stop")
    print()
    
    # Create fetcher
    fetcher = YahooFinanceFetcher(symbol=SYMBOL, interval="1m", lookback="5d")
    
    # Create dashboard
    dashboard = StockPredictionDashboard([
        (6, 64, 'relu', 'Input'),
        (64, 32, 'relu', 'Hidden1'),
        (32, 16, 'relu', 'Hidden2'),
        (16, 1, 'sigmoid', 'Output')
    ], learning_rate=0.001)
    
    # Run
    try:
        history = dashboard.train_dashboard(fetcher, batch_size=16)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        fetcher.stop()
        raise
    
    # Save
    print("\n💾 Saving model...")
    for i, layer in enumerate(dashboard.layers):
        np.save(f'final_layer_{i}_weights.npy', layer.weights)
        np.save(f'final_layer_{i}_biases.npy', layer.biases)
    
    print(f"\n{'#'*80}")
    print("              TRAINING COMPLETE")
    print(f"   Final Win Rate: {dashboard.win_rate*100:.2f}%")
    print(f"   Total Samples: {dashboard.total_samples:,}")
    print(f"   Model saved: final_layer_*.npy")
    print(f"{'#'*80}")
    
    plt.show()