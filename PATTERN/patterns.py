# Shared helper file (do not run it, the other files import it)
import numpy as np
from PIL import Image, ImageDraw

names = ["No Pattern", "Doji", "Bearish Engulfing", "Bullish Engulfing",
         "Morning Star", "Evening Star", "Hammer", "Shooting Star"]


def clean(df):
    """Remove missing, zero, flat (holiday) and impossible candles."""
    if df.empty:
        return df
    df = df[["Open", "High", "Low", "Close"]].dropna()
    good = ((df > 0).all(axis=1) & (df["High"] > df["Low"])
            & (df["High"] >= df[["Open", "Close"]].max(axis=1) * 0.999)
            & (df["Low"] <= df[["Open", "Close"]].min(axis=1) * 1.001))
    return df[good]


def find_pattern(c):
    """c = 5 candles of [Open, High, Low, Close]. Returns a number from 0 to 7."""
    open1, high1, low1, close1 = c[-3]
    open2, high2, low2, close2 = c[-2]
    open3, high3, low3, close3 = c[-1]

    body1, body2, body3 = abs(close1 - open1), abs(close2 - open2), abs(close3 - open3)
    total1, total3 = high1 - low1, high3 - low3
    upper = high3 - max(open3, close3)      # upper wick of last candle
    lower = min(open3, close3) - low3       # lower wick of last candle

    going_down = close2 < c[0][3]           # simple trend check
    going_up = close2 > c[0][3]
    middle1 = (open1 + close1) / 2
    star = body1 >= 0.5 * total1 and body2 <= 0.3 * body1
    small = body3 >= 0.1 * total3           # body is small but not a doji

    if close1 < open1 and star and close3 > open3 and close3 > middle1 and going_down:
        return 4    # Morning Star
    if close1 > open1 and star and close3 < open3 and close3 < middle1 and going_up:
        return 5    # Evening Star
    if (close2 < open2 and close3 > open3 and open3 <= close2
            and close3 >= open2 and body3 > body2 and going_down):
        return 3    # Bullish Engulfing
    if (close2 > open2 and close3 < open3 and open3 >= close2
            and close3 <= open2 and body3 > body2 and going_up):
        return 2    # Bearish Engulfing
    if small and lower >= 2 * body3 and upper <= 0.5 * body3 and going_down:
        return 6    # Hammer
    if small and upper >= 2 * body3 and lower <= 0.5 * body3 and going_up:
        return 7    # Shooting Star
    if body3 <= 0.05 * total3:
        return 1    # Doji
    return 0


def draw_picture(c):
    """Draw 5 candles as a picture (96 high, 40 wide) for the CNN."""
    picture = Image.new("RGB", (40, 96), "black")
    highest = max(candle[1] for candle in c)
    lowest = min(candle[2] for candle in c)
    draw = ImageDraw.Draw(picture)
    for i, candle in enumerate(c):
        o_y, h_y, l_y, c_y = [round((highest - p) / (highest - lowest) * 95) for p in candle]
        color = "green" if candle[3] >= candle[0] else "red"
        x = 3 + i * 8
        draw.line((x, h_y, x, l_y), fill=color)
        draw.rectangle((x - 2, min(o_y, c_y), x + 2, max(o_y, c_y)), fill=color)
    return np.array(picture)