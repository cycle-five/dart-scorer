"""The stream overlay pages (placeholders until the real pages replace them).

``BOARD_PAGE`` is the picture-and-lights page; ``SCORE_PAGE`` is the scoreboard.
Each is one inline HTML document: nothing is fetched from anywhere but the scorer.
"""

BOARD_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dartboard overlay</title>
</head>
<body>
<p>board</p>
</body>
</html>
"""

SCORE_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dartboard scoreboard</title>
</head>
<body>
<p>scoreboard</p>
</body>
</html>
"""
