import yfinance as yf

# NIFTY 50 STOCKS

NIFTY50_STOCKS = [
    "ADANIENT.NS","ADANIPORTS.NS","APOLLOHOSP.NS","ASIANPAINT.NS","AXISBANK.NS",
    "BAJAJ-AUTO.NS","BAJAJFINSV.NS","BAJFINANCE.NS","BHARTIARTL.NS","BPCL.NS",
    "BRITANNIA.NS","CIPLA.NS","COALINDIA.NS","DIVISLAB.NS","DRREDDY.NS",
    "EICHERMOT.NS","GRASIM.NS","HCLTECH.NS","HDFCBANK.NS","HDFCLIFE.NS",
    "HEROMOTOCO.NS","HINDALCO.NS","HINDUNILVR.NS","ICICIBANK.NS","INDUSINDBK.NS",
    "INFY.NS","ITC.NS","JSWSTEEL.NS","KOTAKBANK.NS","LT.NS",
    "LTIM.NS","M&M.NS","MARUTI.NS","NESTLEIND.NS","NTPC.NS",
    "ONGC.NS","POWERGRID.NS","RELIANCE.NS","SBILIFE.NS","SBIN.NS",
    "SUNPHARMA.NS","TATAMOTORS.NS","TATACONSUM.NS","TATASTEEL.NS","TCS.NS",
    "TECHM.NS","TITAN.NS","ULTRACEMCO.NS","UPL.NS","WIPRO.NS",
]

# WATCHLIST

watchlist = []

# ADD STOCK

def add_stock():

    print("\nAvailable stocks (example):")
    

    stock = input("\nEnter stock (e.g. RELIANCE.NS): ").upper()

    if stock not in NIFTY50_STOCKS:

        print(" Only NIFTY50 stocks allowed")
        return

    if stock in watchlist:

        print(" Already added")
        return

    watchlist.append(stock)

    print("Added successfully")

# REMOVE STOCK

def remove_stock():

    stock = input("Enter stock to remove: ").upper()

    if stock in watchlist:

        watchlist.remove(stock)

        print(" Removed")

    else:

        print(" Not in watchlist")

# SHOW WATCHLIST

def show_watchlist():

    if not watchlist:

        print("\nNo stocks in watchlist\n")
        return

    print("\n========== YOUR WATCHLIST ==========\n")

    for stock in watchlist:

        try:

            data = yf.download(
                stock,
                period="1d",
                progress=False,
                auto_adjust=True
            )

            if data.empty:

                print(f"{stock} → No data")
                continue

            # FIXED PRICE
            price = data["Close"].iloc[-1].item()

            print(f"{stock} → ₹{price:.2f}")

        except Exception as e:

            print(f"{stock} → Error: {e}")

# MAIN MENU

while True:

    print("\n================================")
    print("      WATCHLIST MENU")
    print("================================")

    print("1. Add Stock")
    print("2. Remove Stock")
    print("3. Show Watchlist")
    print("4. Exit")

    choice = input("\nEnter choice: ")

    if choice == "1":

        add_stock()

    elif choice == "2":

        remove_stock()

    elif choice == "3":

        show_watchlist()

    elif choice == "4":

        print("\n Exiting...")
        break

    else:

        print("Invalid choice")