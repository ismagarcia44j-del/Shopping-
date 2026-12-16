import csv
import sys
from copy import copy

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

TEST_SIZE = 0.4


def main():

    # Check command-line arguments
    if len(sys.argv) != 2:
        sys.exit("Usage: python shopping.py data")

    # Load data from spreadsheet and split into train and test sets
    evidence, labels = load_data(sys.argv[1])
    X_train, X_test, y_train, y_test = train_test_split(
        evidence, labels, test_size=TEST_SIZE
    )

    # Train model and make predictions
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    sensitivity, specificity = evaluate(y_test, predictions)

    # Print results
    print(f"Correct: {(y_test == predictions).sum()}")
    print(f"Incorrect: {(y_test != predictions).sum()}")
    print(f"True Positive Rate: {100 * sensitivity:.2f}%")
    print(f"True Negative Rate: {100 * specificity:.2f}%")

def load_data(filename):
    """
    Load shopping data from a CSV file `filename` and convert into a list of
    evidence lists and a list of labels. Return a tuple (evidence, labels).

    evidence should be a list of lists, where each list contains the
    following values, in order:
        - Administrative, an integer 
         Administrative_Duration, a floating point number
        - Informational, an integer
         Informational_Duration, a floating point number
        - ProductRelated, an integer
         ProductRelated_Duration, a floating point number
         BounceRates, a floating point number
         ExitRates, a floating point number
         PageValues, a floating point number
         SpecialDay, a floating point number
        * Month, an index from 0 (January) to 11 (December)
        - OperatingSystems, an integer
        - Browser, an integer
        - Region, an integer
        - TrafficType, an integer
        * VisitorType, an integer 0 (not returning) or 1 (returning)
        * Weekend, an integer 0 (if false) or 1 (if true)

    labels should be the corresponding list of labels, where each label
    is 1 if Revenue is true, and 0 otherwise.
    """
    evidence = []
    labels =[]
    with open(filename, newline='') as csvfile:
        reader = csv.DictReader(csvfile)

        for dicti_copy in reader:
            str_to_float(dicti_copy,'Administrative_Duration', 'Informational_Duration', 
                        'ProductRelated_Duration', 'BounceRates', 'ExitRates', 'PageValues',
                        'SpecialDay'
                        )
            str_to_int(dicti_copy,'Administrative','Informational','ProductRelated',
                       'OperatingSystems','Browser','Region','TrafficType'
                       )
            month_to_number(dicti_copy)
            visitor_type(dicti_copy)
            weekend(dicti_copy)
            revenue(dicti_copy)
            labels.append(dicti_copy.pop('Revenue'))
            evidence.append(list(dicti_copy.values()))

    return (evidence,labels)

def train_model(evidence, labels):
    """
    Given a list of evidence lists and a list of labels, return a
    fitted k-nearest neighbor model (k=1) trained on the data.
    """
    return KNeighborsClassifier(n_neighbors = 1).fit(evidence, labels)

def evaluate(labels, predictions):
    """
    Given a list of actual labels and a list of predicted labels,
    return a tuple (sensitivity, specificity).

    Assume each label is either a 1 (positive) or 0 (negative).

    `sensitivity` should be a floating-point value from 0 to 1
    representing the "true positive rate": the proportion of
    actual positive labels that were accurately identified.

    `specificity` should be a floating-point value from 0 to 1
    representing the "true negative rate": the proportion of
    actual negative labels that were accurately identified.
    """
    sensitivity = len([pred for lab, pred in zip(labels,predictions) if lab == 1 and pred == lab])/ sum(labels)
    specificity = len([pred for lab, pred in zip(labels,predictions) if lab == 0 and pred == lab])/ (len(labels)-sum(labels))

    return (sensitivity, specificity)

def str_to_float(dicti_copy,*args):
    """
    Turning string numbers into float numbers
    """
    for column in args:
        dicti_copy[column] = float(dicti_copy[column])

def str_to_int(dicti_copy,*args):
    """
    Turning string numbers into float numbers
    """
    for column in args:
        dicti_copy[column] = int(dicti_copy[column])

def month_to_number(dicti_copy):
    """
    Changing abreviation months into numbers: an index from 0 (January) to 11 (December)
    """
    months = {
    "Aug": 7,
    "Dec": 11,
    "Feb": 1,
    "Jul": 6,
    "June": 5,
    "Mar": 2,
    "May": 4,
    "Nov": 10,
    "Oct": 9,
    "Sep": 8
                }
    dicti_copy['Month'] = months[dicti_copy['Month']]

def visitor_type(dicti_copy):
    """
    Turning fixed text into int: an integer 0 (not returning) or 1 (returning)
    """
    if dicti_copy['VisitorType'] == 'Returning_Visitor':
        dicti_copy['VisitorType'] = 1
    else:
        dicti_copy['VisitorType'] = 0

def weekend(dicti_copy):
    """
    Turned Boolean into int: an integer 0 (if false) or 1 (if true)
    """
    if dicti_copy['Weekend'] == 'TRUE':
        dicti_copy['Weekend'] = 1
    else:
        dicti_copy['Weekend'] = 0

def revenue(dicti_copy):
    """
    Turned Boolean into int: 1 if Revenue is true, and 0 otherwise
    """
    if dicti_copy['Revenue'] == 'TRUE':
        dicti_copy['Revenue'] = 1
    else:
        dicti_copy['Revenue'] = 0

if __name__ == "__main__":
    main()
