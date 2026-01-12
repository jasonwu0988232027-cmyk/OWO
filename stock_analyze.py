import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

# --- Streamlit 頁面設定 ---
st.set_page_config(page_title="RSI 量化交易回測 (止損+加碼限制版)", layout="wide")

class RSITradingStrategy:
    def __init__(self, df, rsi_period=14, oversold=20, overbought=80, 
                 profit_take_rsi=60, profit_take_pct=0.3, 
                 initial_capital=1000000, entry_pct=0.1,
                 buy_fee_rate=0.001425, sell_fee_rate=0.004425,
                 max_entries=5, stop_loss_pct=0.10):
        """
        初始化策略
        :param max_entries: 最大加碼次數 (買入上限)
        :param stop_loss_pct: 止損百分比 (e.g., 0.10 表示 10%)
        """
        self.df = df.copy()
        self.rsi_period = rsi_period
        self.oversold = oversold
        self.overbought = overbought
        self.profit_take_rsi = profit_take_rsi
        self.profit_take_pct = profit_take_pct
        
        self.initial_capital = initial_capital
        self.entry_pct = entry_pct
        self.buy_fee_rate = buy_fee_rate
        self.sell_fee_rate = sell_fee_rate
        
        self.max_entries = max_entries
        self.stop_loss_pct = stop_loss_pct
        
        self.trades = [] # 儲存交易紀錄

    def calculate_indicators(self):
        """計算 RSI 指標"""
        if isinstance(self.df.columns, pd.MultiIndex):
            self.df.columns = self.df.columns.get_level_values(0)

        delta = self.df['Close'].diff()
        gain = (delta.where(delta > 0, 0))
        loss = (-delta.where(delta < 0, 0))

        # 使用 Wilder's Smoothing
        avg_gain = gain.ewm(com=self.rsi_period - 1, min_periods=self.rsi_period).mean()
        avg_loss = loss.ewm(com=self.rsi_period - 1, min_periods=self.rsi_period).mean()

        rs = avg_gain / avg_loss
        self.df['RSI'] = 100 - (100 / (1 + rs))
        self.df.dropna(inplace=True)

    def run_backtest(self):
        """
        執行真實資金回測 (包含訊號判斷、加碼限制、止損邏輯)
        """
        self.trades = []
        
        # 資金狀態初始化
        cash = self.initial_capital
        holdings = 0 # 持有股數
        
        # 交易佇列 (FIFO): [股數, 單價, 時間]
        inventory = [] 
        
        equity_curve = [] # 每日淨值紀錄
        
        # 用來記錄操作動作以便繪圖
        # 0: 無, 1: 買入, 2: 部分獲利, -1: 獲利清倉, -2: 止損
        actions = [] 

        entry_amount = self.initial_capital * self.entry_pct

        for index, row in self.df.iterrows():
            rsi_val = row['RSI']
            price = row['Close']
            action_code = 0
            
            # --- 0. 計算當前平均成本 & 檢查止損 ---
            avg_cost = 0
            if holdings > 0:
                total_cost_basis = sum(item['shares'] * item['price'] for item in inventory)
                avg_cost = total_cost_basis / holdings
                
                # 計算未實現損益率
                unrealized_pnl = (price - avg_cost) / avg_cost
                
                # 觸發止損
                if unrealized_pnl <= -self.stop_loss_pct:
                    # 強制全部賣出
                    revenue = holdings * price * (1 - self.sell_fee_rate)
                    cash += revenue
                    
                    real_cost = total_cost_basis * (1 + self.buy_fee_rate)
                    net_profit = revenue - real_cost
                    roi = net_profit / real_cost
                    
                    latest_buy_time = inventory[-1]['time']
                    
                    self.trades.append({
                        '類型': '止損賣出',
                        '時間': index,
                        '買入時間': latest_buy_time,
                        '股數': holdings,
                        '買入均價': avg_cost,
                        '賣出價格': price,
                        '獲利金額': net_profit,
                        '報酬率': roi
                    })
                    
                    holdings = 0
                    inventory = []
                    action_code = -2 # 標記為止損
            
            # --- 如果沒有觸發止損，繼續檢查其他策略訊號 ---
            if action_code != -2:
                
                # 1. 全部清倉 (獲利)
                if rsi_val > self.overbought and holdings > 0:
                    revenue = holdings * price * (1 - self.sell_fee_rate)
                    cash += revenue
                    
                    total_cost_basis = sum(item['shares'] * item['price'] for item in inventory)
                    real_cost = total_cost_basis * (1 + self.buy_fee_rate)
                    net_profit = revenue - real_cost
                    roi = net_profit / real_cost
                    
                    avg_buy_price = total_cost_basis / holdings
                    latest_buy_time = inventory[-1]['time']

                    self.trades.append({
                        '類型': '獲利清倉',
                        '時間': index,
                        '買入時間': latest_buy_time,
                        '股數': holdings,
                        '買入均價': avg_buy_price,
                        '賣出價格': price,
                        '獲利金額': net_profit,
                        '報酬率': roi
                    })
                    
                    holdings = 0
                    inventory = []
                    action_code = -1

                # 2. 部分獲利
                elif rsi_val > self.profit_take_rsi and holdings > 0:
                    # 簡單檢查：這一波是否已經調節過？
                    # 這裡簡化邏輯：只要 RSI 高檔且有庫存就檢查，但為了避免連續賣出，
                    # 我們可以檢查上一筆交易是否為部分獲利且發生在近期
                    # (此處採用簡易版：只要條件符合就觸發，但通常 RSI 會在區間震盪，可能多次觸發)
                    # 為避免過度頻繁交易，這裡假設一個波段(inventory未清空前)只觸發一次有點難實作
                    # 改為：若 RSI > 閾值 且 庫存批數 > 1 (還有得賣) 才執行
                    
                    if len(inventory) > 1: # 至少剩一筆底倉
                        batches_to_sell = max(1, int(round(len(inventory) * self.profit_take_pct)))
                        # 確保不賣光
                        if batches_to_sell >= len(inventory):
                            batches_to_sell = len(inventory) - 1
                        
                        if batches_to_sell > 0:
                            total_shares_sold = 0
                            total_cost_basis = 0
                            latest_buy_time = inventory[batches_to_sell-1]['time']
                            
                            for _ in range(batches_to_sell):
                                batch = inventory.pop(0)
                                total_shares_sold += batch['shares']
                                total_cost_basis += (batch['shares'] * batch['price'])
                            
                            revenue = total_shares_sold * price * (1 - self.sell_fee_rate)
                            cash += revenue
                            holdings -= total_shares_sold
                            
                            avg_buy_price = total_cost_basis / total_shares_sold
                            real_cost = total_cost_basis * (1 + self.buy_fee_rate)
                            net_profit = revenue - real_cost
                            roi = net_profit / real_cost
                            
                            self.trades.append({
                                '類型': '部分獲利',
                                '時間': index,
                                '買入時間': latest_buy_time,
                                '股數': total_shares_sold,
                                '買入均價': avg_buy_price,
                                '賣出價格': price,
                                '獲利金額': net_profit,
                                '報酬率': roi
                            })
                            action_code = 2

                # 3. 買入/加碼 (需檢查 max_entries)
                elif rsi_val < self.oversold:
                    # 檢查目前庫存批數是否已達上限
                    if len(inventory) < self.max_entries:
                        if cash > 0:
                            target_amount = min(entry_amount, cash)
                            shares_to_buy = int(target_amount / (price * (1 + self.buy_fee_rate)))
                            
                            if shares_to_buy > 0:
                                cost = shares_to_buy * price * (1 + self.buy_fee_rate)
                                cash -= cost
                                holdings += shares_to_buy
                                
                                inventory.append({
                                    'shares': shares_to_buy,
                                    'price': price,
                                    'time': index
                                })
                                action_code = 1
            
            actions.append(action_code)
            
            # --- 每日結算淨值 ---
            current_equity = cash + (holdings * price)
            equity_curve.append(current_equity)

        # 將操作紀錄寫回 df 以便繪圖
        self.df['Action'] = actions

        # --- 績效統計 ---
        if not self.trades:
            return 0, 0, 0, 0, 0, self.initial_capital

        final_equity = equity_curve[-1]
        total_return = (final_equity - self.initial_capital) / self.initial_capital
        
        days = (self.df.index[-1] - self.df.index[0]).days
        if days > 0:
            cagr = (final_equity / self.initial_capital) ** (365 / days) - 1
        else:
            cagr = 0

        wins = [t for t in self.trades if t['報酬率'] > 0]
        win_rate = len(wins) / len(self.trades)

        avg_pnl = np.mean([t['報酬率'] for t in self.trades])

        equity_series = pd.Series(equity_curve)
        running_max = equity_series.cummax()
        drawdown = (equity_series - running_max) / running_max
        max_drawdown = drawdown.min()

        return total_return, cagr, win_rate, max_drawdown, avg_pnl, final_equity

    def plot_results(self, ticker):
        """繪製圖表"""
        plot_df = self.df.copy()
        # 1小時 K 線，顯示時間
        plot_df['DateStr'] = plot_df.index.strftime('%Y-%m-%d %H:%M')
        plot_df['x_index'] = np.arange(len(plot_df))

        fig = make_subplots(
            rows=2, cols=1, 
            shared_xaxes=True, 
            vertical_spacing=0.03, 
            row_heights=[0.7, 0.3],
            subplot_titles=(f'{ticker} 1小時K線走勢', 'RSI 指標')
        )

        # K 線
        fig.add_trace(go.Candlestick(
            x=plot_df['x_index'],
            open=plot_df['Open'], high=plot_df['High'],
            low=plot_df['Low'], close=plot_df['Close'],
            name='K線', text=plot_df['DateStr']
        ), row=1, col=1)

        # 買入標記
        buy_signals = plot_df[plot_df['Action'] == 1]
        fig.add_trace(go.Scatter(
            x=buy_signals['x_index'], y=buy_signals['Low']*0.98,
            mode='markers', marker=dict(symbol='triangle-up', size=10, color='green'),
            name='買入/加碼'
        ), row=1, col=1)

        # 部分獲利標記
        partial_signals = plot_df[plot_df['Action'] == 2]
        fig.add_trace(go.Scatter(
            x=partial_signals['x_index'], y=partial_signals['High']*1.01,
            mode='markers', marker=dict(symbol='circle', size=8, color='orange'),
            name='部分獲利'
        ), row=1, col=1)

        # 獲利清倉標記
        sell_signals = plot_df[plot_df['Action'] == -1]
        fig.add_trace(go.Scatter(
            x=sell_signals['x_index'], y=sell_signals['High']*1.02,
            mode='markers', marker=dict(symbol='triangle-down', size=10, color='blue'),
            name='獲利清倉'
        ), row=1, col=1)
        
        # 止損賣出標記 (紫色 X)
        stop_signals = plot_df[plot_df['Action'] == -2]
        fig.add_trace(go.Scatter(
            x=stop_signals['x_index'], y=stop_signals['High']*1.02,
            mode='markers', marker=dict(symbol='x', size=10, color='purple', line_width=2),
            name='止損賣出'
        ), row=1, col=1)

        # RSI
        fig.add_trace(go.Scatter(
            x=plot_df['x_index'], y=plot_df['RSI'],
            name='RSI', line=dict(color='purple')
        ), row=2, col=1)

        fig.add_hline(y=self.overbought, line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=self.profit_take_rsi, line_dash="dot", line_color="orange", row=2, col=1)
        fig.add_hline(y=self.oversold, line_dash="dash", line_color="green", row=2, col=1)

        # X 軸
        total_len = len(plot_df)
        step = max(1, total_len // 15)
        tick_indices = list(range(0, total_len, step))
        tick_vals = plot_df['x_index'].iloc[tick_indices].values
        tick_text = plot_df['DateStr'].iloc[tick_indices].values

        fig.update_layout(height=700, xaxis_rangeslider_visible=False, showlegend=True)
        fig.update_xaxes(tickvals=tick_vals, ticktext=tick_text, tickangle=-45, type='linear')

        return fig

# --- 快取函數 ---
@st.cache_data
def load_data(ticker, start, end, interval="1h"):
    try:
        # 修改回 1h
        df = yf.download(ticker, start=start, end=end, interval=interval, progress=False)
        if df.empty: return None
        return df
    except Exception as e:
        return None

# --- Streamlit 主程式 ---
def main():
    st.title("📈 RSI 真實資金回測 (1小時線+止損+加碼限制)")
    
    # --- 參數設定 ---
    st.sidebar.header("💰 資金與成本")
    initial_capital = st.sidebar.number_input("初始資金 (TWD)", value=1000000, step=100000)
    entry_pct = st.sidebar.slider("單次進場資金比例 (%)", 5, 50, 10, help="每次買入訊號使用總資金的多少百分比") / 100.0
    
    col_fee1, col_fee2 = st.sidebar.columns(2)
    with col_fee1:
        buy_fee = st.number_input("買入費率 (%)", value=0.1425, step=0.01, format="%.4f") / 100
    with col_fee2:
        sell_fee = st.number_input("賣出費率+稅 (%)", value=0.4425, step=0.01, format="%.4f", help="含證交稅 0.3%") / 100

    st.sidebar.markdown("---")
    st.sidebar.header("⚙️ 策略參數")
    ticker_input = st.sidebar.text_input("股票代號", value="2330")
    
    # 1小時線，預設拉半年 (180天)
    start_date = st.sidebar.date_input("開始日期", value=datetime.now() - timedelta(days=180))
    end_date = st.sidebar.date_input("結束日期", value=datetime.now())
    
    st.sidebar.subheader("進出場設定")
    rsi_period = st.sidebar.slider("RSI 週期", 5, 30, 14)
    oversold = st.sidebar.number_input("買入(超賣)", value=20)
    max_entries = st.sidebar.number_input("最大加碼次數", min_value=1, max_value=10, value=5, help="單一交易波段最多買進幾次")
    
    st.sidebar.subheader("獲利與止損")
    profit_take_rsi = st.sidebar.slider("部分獲利 RSI", 40, 75, 60)
    profit_take_pct = st.sidebar.slider("調節比例 (%)", 10, 90, 30) / 100.0
    overbought = st.sidebar.number_input("獲利清倉(超買)", value=80)
    
    stop_loss_percent = st.sidebar.number_input("止損百分比 (%)", min_value=1.0, max_value=50.0, value=10.0, step=0.5, help="虧損超過此比例強制賣出")
    stop_loss_pct = stop_loss_percent / 100.0

    if st.sidebar.button("執行回測", type="primary"):
        # 數據下載
        ticker_search = ticker_input
        raw_df = None
        
        if ticker_input.isdigit():
            for suffix in ['.TW', '.TWO']:
                ticker_try = f"{ticker_input}{suffix}"
                with st.spinner(f"搜尋 {ticker_try}..."):
                    raw_df = load_data(ticker_try, start_date, end_date, interval="1h")
                    if raw_df is not None and not raw_df.empty:
                        ticker_search = ticker_try
                        break
        else:
            with st.spinner(f"下載 {ticker_input}..."):
                raw_df = load_data(ticker_input, start_date, end_date, interval="1h")

        if raw_df is None or raw_df.empty:
            st.error("❌ 無法下載數據 (Yahoo Finance 1小時線限制約730天內)")
            return

        # 執行策略
        strategy = RSITradingStrategy(
            raw_df, rsi_period, oversold, overbought, 
            profit_take_rsi, profit_take_pct, 
            initial_capital, entry_pct, buy_fee, sell_fee,
            max_entries, stop_loss_pct
        )
        strategy.calculate_indicators()
        # strategy.generate_signals() # 已整合至 run_backtest
        res = strategy.run_backtest()
        
        # 解包結果
        total_ret, cagr, win_rate, mdd, avg_roi, final_equity = res
        
        # --- 顯示績效 ---
        if strategy.trades:
            st.subheader("📊 帳戶績效總覽")
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("期末淨值", f"${final_equity:,.0f}", delta=f"${final_equity-initial_capital:,.0f}")
            col2.metric("總報酬率", f"{total_ret:.2%}")
            col3.metric("年化報酬 (CAGR)", f"{cagr:.2%}")
            col4.metric("交易勝率", f"{win_rate:.2%}")
            col5.metric("最大回撤", f"{mdd:.2%}", delta_color="inverse")

            st.subheader("📉 走勢圖")
            st.plotly_chart(strategy.plot_results(ticker_search), use_container_width=True)

            with st.expander("查看詳細交易紀錄", expanded=True):
                trades_df = pd.DataFrame(strategy.trades)
                
                # 格式化日期
                trades_df['時間'] = trades_df['時間'].dt.strftime('%Y-%m-%d %H:%M')
                trades_df['買入時間'] = trades_df['買入時間'].dt.strftime('%Y-%m-%d %H:%M')
                
                def style_roi(v): return f"color: {'green' if v>0 else 'red'}; font-weight: bold"
                def style_type(v): 
                    if '止損' in v: return "color: purple; font-weight: bold"
                    if '部分' in v: return "color: orange; font-weight: bold"
                    return "color: blue; font-weight: bold"

                st.dataframe(
                    trades_df[['類型', '買入時間', '時間', '股數', '買入均價', '賣出價格', '獲利金額', '報酬率']]
                    .style
                    .format({
                        '買入均價': '{:.2f}', '賣出價格': '{:.2f}', 
                        '獲利金額': '{:,.0f}', '報酬率': '{:.2%}'
                    })
                    .map(style_roi, subset=['報酬率', '獲利金額'])
                    .map(style_type, subset=['類型'])
                )
        else:
            st.warning("此區間內無交易產生")

if __name__ == "__main__":
    main()
