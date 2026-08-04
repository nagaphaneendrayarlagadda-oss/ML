from flask import Flask, render_template
from fontTools.diff import summarize

#import pandas as pd
app=Flask(__name__)
@app.route("/load")
def load_page():
    df=load_data()
    summary=summarize(df)
    return render_template(df)
    return render_template("load.html")
def home ():
    return "Hello World"
if __name__=="__main__":
    app.run(debug=True)
