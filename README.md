# TMCFI 1.0 Lite
本機：pip install -r requirements.txt；streamlit run app.py。
雲端：將本資料夾所有檔案上傳 GitHub repository，至 https://share.streamlit.io/ 建立 app，入口 app.py。
FinMind API 自動下載為待實網驗證功能，可能需要 Token 或付費權限。CSV 可替代，date、adj_close 必填；volume、foreign_net、trust_net、margin_balance、short_borrow_balance、large_holder_pct、active_buy、active_sell 選填。成交量及法人張股單位須一致；大戶資料須以實際公布日對齊且不得使用未來資訊。不得將缺漏交易日視為正常連續交易日。資料下載按鈕為手動更新，未排程。無持久雲端資料庫、越南串接或正式 CRI 權重。樣本重疊且未做樣本外驗證，不是交易建議。
