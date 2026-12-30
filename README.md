# Premier League Match Predictor

A full-stack web app that uses machine learning to predict Premier League results, then checks itself against what really happened.

Final Year Project, BSc (Hons) Computing, Atlantic Technological University, 2025–26.

**[Watch the demo](https://go.screenpal.com/watch/cOfOqKnOks3)** · **[Read the dissertation](FYP_Dissertation.pdf)**

## The problem

Football is hard to predict. Matches often turn on a single goal, and even commercial models with private data struggle to get past about 55% accuracy.

I wanted to answer one question: **how close can machine learning get using only public data?** To test that fairly, the system had to predict real fixtures before they were played, not just score well on old results.

## My approach

1. **Data:** 2,261 matches from three seasons (2023–24 to 2025–26), plus live league standings from the football-data.org API.
2. **Features:** 16 per match, covering recent form, goals scored and conceded, draw rates and league position.
3. **Models:** compared Logistic Regression, Random Forest and Decision Tree, splitting the data by season so models were tested on later matches than they trained on.
4. **Application:** a Flask API serves predictions from PostgreSQL to a React dashboard.
5. **Evaluation:** a script compares each stored prediction with the real result after every gameweek.

### Why these technologies

| Choice | Reason |
|---|---|
| Logistic Regression | Best of the three models in the comparison, and easy to interpret |
| Flask | The project needed a small REST API, not a full web framework |
| PostgreSQL | Stores predictions so they can be checked against real results later |
| React | Separate pages for predictions, history, model comparison and team stats |

## Problems I solved

**The model never predicted a draw.** Draws were only about 25% of the training data, so the model learned to ignore them. I added a rule: if no outcome reaches 40% probability, predict a draw. This helped, but draws are still the weakest area.

**Team names didn't match.** One source used "Man City" and another used "Manchester City FC". I added a mapping that converts every name to one standard form.

**It favoured home teams.** In gameweek 29 it got only 1 of 10 right, because five away teams won and it had predicted one. Error analysis traced this to home advantage in the older training data.

## Results

Tested on 68 real matches across gameweeks 27–33 of the 2025–26 season:

| Gameweek | Correct |
|---|---|
| 27 | 3 / 10 |
| 28 | 4 / 10 |
| 29 | 1 / 10 |
| 30 | 3 / 10 |
| 31 | 4 / 8 |
| 32 | 4 / 10 |
| 33 | 6 / 10 |
| **Overall** | **25 / 68 (36.8%)** |

This missed my 40–50% target, and always picking the home team would score about 45% on historical data. Testing on real fixtures exposed that gap, which the 59.7% score from model development had hidden.

### What I would do next

- Handle class imbalance during training with class weights or resampling, instead of a fixed threshold
- Add injury and line-up data
- Reduce the home bias by giving recent seasons more weight
- Measure every model against the "always pick home" baseline from the start

## Tech stack

**Back end:** Python 3.12, Flask, PostgreSQL, scikit-learn, pandas
**Front end:** React, React Router, Tailwind CSS, Axios

## Run it locally

You need Python 3.12+, Node.js 18+, PostgreSQL and a free [football-data.org](https://www.football-data.org/client/register) API key.

```bash
git clone https://github.com/mohelmahi02/FYP.git
cd FYP
pip install -r requirements.txt
```

Create a `.env` file in the project root (never commit it):

```
DATABASE_URL=your_postgresql_url
FOOTBALL_DATA_API_KEY=your_api_key
```

Set up the database and start the API:

```bash
python init_render_db.py
python app.py
```

In a second terminal, start the front end:

```bash
cd frontend
npm install
npm start
```

## API

| Endpoint | Returns |
|---|---|
| `GET /api/health` | Health check |
| `GET /api/predictions` | Upcoming predictions |
| `GET /api/history` | Past predictions and results |
| `GET /api/accuracy` | Overall accuracy |
| `GET /api/models` | Model comparison |
| `GET /api/standings` | Current league table |

## Author

Mohammad Elmahi · [LinkedIn](https://ie.linkedin.com/in/mohammad-elmahi)

Supervised by Gerard Harrison. Data from football-data.org and Kaggle.
