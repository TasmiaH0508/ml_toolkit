import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from scipy import stats

import statsmodels.api as sm
import statsmodels.formula.api as smf

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.cluster import KMeans
from sklearn.metrics import roc_curve, roc_auc_score

import seaborn as sns

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# ==========================================
# (Numerical summary) Statistical analysis
# ==========================================
'''
arr here is referring to a Panda series object. 
'''
class NumericSummaryUtils:
    @staticmethod
    def get_frequency_table(arr, is_proportion=False):
        return arr.value_counts(normalize=is_proportion)

    @staticmethod
    def get_mean(arr):
        return np.mean(arr)

    @staticmethod
    def get_median(arr):
        return np.median(arr)

    @staticmethod
    def get_IQR(arr):
        return arr.quantile(0.75) - arr.quantile(0.25)

    @staticmethod
    def get_sample_variance_using_pandas(arr):
        # since default is ddof=1 in pandas
        return arr.var()

    @staticmethod
    def get_sample_variance_using_numpy(arr):
        # since default is ddof=0 in numPy
        return np.var(arr, ddof=1)

    @staticmethod
    def get_population_variance_using_pandas(arr):
        return arr.var(ddof=0)

    @staticmethod
    def get_population_variance_using_numpy(arr):
        return np.var(arr)

    @staticmethod
    def get_sample_sd_using_pandas(arr):
        return arr.std()

    @staticmethod
    def get_sample_sd_using_numpy(arr):
        return np.std(arr, ddof=1)

    @staticmethod
    def get_population_sd_using_pandas(arr):
        return arr.std(ddof=0)

    @staticmethod
    def get_population_sd_using_numpy(arr):
        return np.std(arr)

    @staticmethod
    def get_correlation(arr1, arr2):
        return arr1.corr(arr2)

    @staticmethod
    def get_numeric_summary(arr):
        return arr.describe()


# ==========================================
# (Graphical summary) Graph plotting
# ==========================================
class GraphicalSummaryUtils:
    @staticmethod
    def generate_histogram(arr, xlabel, ylabel, title, is_density, colour='lightblue', 
                            edge_colour='black', show_density_line=False, num_intervals=200, density_curve_colour='red'):
        plt.hist(arr, density=is_density, color=colour, edgecolor=edge_colour)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)

        if show_density_line: # draws a theoretical line as to what the data distributiom would have looked like if it was normal
            kde = stats.gaussian_kde(arr)
            # xs is an array with num_intervals elems
            xs = np.linspace(arr.min(), arr.max(), num_intervals)
            plt.plot(xs, kde(xs), color=density_curve_colour) 

        plt.show()

    @staticmethod
    def generate_histogram_with_normal_density_line(arr, xlabel, ylabel, title, is_density, colour='lightblue', edge_colour='black'):
        # is_density here is typically set as True, since we are overlaying a curve on top
        plt.hist(arr, density=is_density, color=colour, edgecolor=edge_colour)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)

        n = len(arr)
        x = np.linspace(0, arr.max(), n)
        y = stats.norm.pdf(x, loc=arr.mean(), scale=arr.std())
        plt.plot(x, y, color="red")             # normal density curve, shows what the distribution would have looked like if normal
        plt.show()

    @staticmethod
    def generate_multiple_histograms_in_same_grid(list_of_arr, list_of_titles, x_label, y_label, x_axis_start, x_axis_end, y_axis_start, y_axis_end, num_hist_row=1, num_hist_col=2, is_density=True, fig_size=(8, 4)):
        # figsize is size in inches
        # axes are created individually for all subplots
        _, axes = plt.subplots(num_hist_row, num_hist_col, figsize=fig_size)

        num_subplots = len(list_of_arr)
        for i in range(num_subplots):
            axes[i].hist(list_of_arr[i], density=is_density, color='lightblue', edgecolor='black')
            axes[i].set_title(list_of_titles[i])
            # so y axis is like: y_axis_start ... y_axis_end
            axes[i].set_ylim(y_axis_start, y_axis_end)
            axes[i].set_xlim(x_axis_start, x_axis_end)
            axes[i].set_xlabel(x_label)
            axes[i].set_ylabel(y_label)

        plt.tight_layout()
        plt.show()

    @staticmethod
    def generate_boxplot(arr, ylabel, title):
        plt.boxplot(arr.dropna())
        plt.ylabel(ylabel)
        plt.title(title)
        plt.show()

    @staticmethod
    def get_outliers_using_boxplot(arr):
        bp = plt.boxplot(arr.dropna())
        outlier_values = bp['fliers'][0].get_ydata()
        return outlier_values

    @staticmethod
    def get_outlier_indices(arr):
        q1 = arr.quantile(0.25)
        q3 = arr.quantile(0.75)
        iqr = q3 - q1
        is_outlier_arr = np.logical_or(arr < q1 - 1.5 * iqr, arr > q3 + 1.5 * iqr)
        return arr.index[is_outlier_arr]

    @staticmethod
    def get_boxplot_outlier_indices(arr):
        q1 = arr.quantile(0.25)
        q3 = arr.quantile(0.75)
        iqr = q3 - q1
        outlier_indices = np.where((arr < q1 - 1.5 * iqr) | (arr > q3 + 1.5 * iqr))
        return outlier_indices

    @staticmethod
    def generate_boxplot_groupwise(data, col_name:str, group_name:str, title, xlabel, ylabel):
        data.boxplot(column=col_name, by=group_name)

        plt.title(title)
        plt.suptitle('')
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.show()

    @staticmethod
    def generate_qq_plot(arr, title):
        stats.probplot(arr, dist="norm", plot=plt)
        plt.title(title)
        plt.show()

    @staticmethod
    def generate_scatter_plot(x, y, x_label, y_label, title):
        plt.scatter(x, y)
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.title(title)
        plt.show()

    @staticmethod
    def generate_multiple_scatterplots_in_same_grid(list_of_x_vals: list, list_of_y_vals: list, list_of_labels: list, x_label, y_label, colours=('black', 'red', 'blue'), markers=('o', '^', 'x'), fig_size=(4, 3)):
        # fig_size in inches
        plt.figure(figsize=fig_size)

        # add more markers and colours if needed 
        num_plots = len(list_of_x_vals)
        for i in range(num_plots):
            plt.scatter(list_of_x_vals[i], list_of_y_vals[i], marker=markers[i], color=colours[i], label=list_of_labels[i])

        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.legend()
        plt.show()

    @staticmethod
    def get_contingency_table(arr1, arr2):
        tab = pd.crosstab(arr1, arr2) 
        return tab

    @staticmethod
    def get_row_proportions_from_contingency_table(tab):
        prop_row = tab.div(tab.sum(axis=1), axis=0)
        return prop_row

    @staticmethod
    def get_col_proportions_from_contingency_table(tab):
        prop_row = tab.div(tab.sum(axis=0), axis=1)
        return prop_row

    @staticmethod
    def plot_line_graph(x, y, xlabel, ylabel, title):
        plt.plot(x, y, marker='o')
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.show()


# ==========================================
# Data preprocessing before model building
# ========================================== 
class DataUtils:
    @staticmethod
    def convert_variables_to_categorical(data, col_names:list):
        '''
        Important for decision trees.  

        Returns `void`. Mutates in place. 
        '''
        data[col_names] = data[col_names].astype(str)

    @staticmethod
    def get_train_test_split(X, y, test_size, random_state=1101, is_stratify=False):
        '''
        Returns `train_X, test_X, train_Y, test_Y`
        '''
        # set is_stratify to True in the case of imbalanced data (1-99), so that training data can reflect this imbalance
        train_X, test_X, train_Y, test_Y = train_test_split(X, y, test_size=test_size, random_state=random_state)
        if is_stratify:
            train_X, test_X, train_Y, test_Y = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
        return train_X, test_X, train_Y, test_Y # all are df

# ==========================================
# Linear regression
# ==========================================
class LinearRegressionUtils:
    @staticmethod
    def get_correlation(x, y):
        return np.corrcoef(x, y)[0, 1]

    # kept for reference
    @DeprecationWarning
    def get_formula_string_for_lm(predictor_string, list_quantitative_regressor_string:list, list_categorical_regressor_string:list, 
                                    dict_reference_level=None, numerical_categorical=list):
        parts = []
        parts.append(predictor_string)
        parts.append(" ~ ")

        for i in range(len(list_quantitative_regressor_string)):
            parts.append(list_quantitative_regressor_string[i])

            is_last = (i == (len(list_quantitative_regressor_string) - 1)) and len(list_categorical_regressor_string) == 0
            if not is_last:
                parts.append(' + ')

        for j in range(len(list_categorical_regressor_string)):
            parts.append('C(')
            parts.append(list_categorical_regressor_string[j])

            has_reference_level_non_numeric = dict_reference_level is not None and list_categorical_regressor_string[j] in dict_reference_level and list_categorical_regressor_string[i] not in numerical_categorical
            has_reference_level_numeric = dict_reference_level is not None and list_categorical_regressor_string[j] in dict_reference_level

            if has_reference_level_non_numeric:
                parts.append(", Treatment(reference='")
                parts.append(dict_reference_level[list_categorical_regressor_string[j]])
                parts.append("'))")
            elif has_reference_level_numeric:
                # if is of numeric type, having additional quotes can have problems
                parts.append(", Treatment(reference=")
                parts.append(dict_reference_level[list_categorical_regressor_string[j]])
                parts.append("))")
            else:
                parts.append(')')

            is_last = j == (len(list_categorical_regressor_string) - 1)
            if not is_last:
                parts.append(' + ')

        result = "".join(parts)
        return result

    @staticmethod
    def get_fitted_model(df, formula_string, show_summary=True, show_coefficient_table=False, num_dp=6):
        '''
        If intending to transform a variable, which can be the response or a regressor, add a column to
        `df` first. 
        '''
        model = smf.ols(formula_string, data=df).fit()

        if show_summary:
            print(model.summary())

        if show_coefficient_table:
            print(model.summary2().tables[1].round(num_dp))
        return model

    @staticmethod
    def predict_with_fitted_model(fitted_model, test_df):
        return fitted_model.predict(test_df)

    @staticmethod
    def get_residual_standard_error(fitted_model):
        return fitted_model.mse_resid

    @staticmethod
    def get_residuals(fitted_model):
        return fitted_model.resid

# ==========================================
# Evaluating classifier models
# ==========================================
class ClassiferEvalUtils:
    '''
    Positive label here represents label corresponding to 1
    '''
    @staticmethod
    def get_confusion_matrix(test_y, pred, positive_label, negative_label):
        '''
        `pred` is such that the threshold has already been applied. 
        '''
        tp = np.sum(np.logical_and(test_y == positive_label, pred == positive_label))
        fp = np.sum(np.logical_and(test_y == negative_label, pred == positive_label))
        fn = np.sum(np.logical_and(test_y == positive_label, pred == negative_label))
        tn = np.sum(np.logical_and(test_y == negative_label, pred == negative_label))

        cm = np.array([[tp, fn],
                       [fp, tn]])
        return cm

    @staticmethod
    def get_tpr(test_y, pred, positive_label, negative_label):
        '''
        `pred` is such that the threshold has already been applied. 
        '''
        cm = ClassiferEvalUtils.get_confusion_matrix(test_y, pred, positive_label, negative_label)
        tp = cm[0, 0]
        fn = cm[0, 1]
        return tp / (tp + fn)

    @staticmethod
    def get_fpr(test_y, pred, positive_label, negative_label):
        '''
        `pred` is such that the threshold has already been applied. 
        '''
        cm = ClassiferEvalUtils.get_confusion_matrix(test_y, pred, positive_label, negative_label)
        tn = cm[1, 1]
        fp = cm[1, 0]
        return fp / (fp + tn)

    @staticmethod
    def get_fnr(test_y, pred, positive_label, negative_label):
        '''
        `pred` is such that the threshold has already been applied. 
        '''
        cm = ClassiferEvalUtils.get_confusion_matrix(test_y, pred, positive_label, negative_label)
        fn = cm[0, 1]
        tp = cm[0, 0]
        return fn / (fn + tp)

    @staticmethod
    def get_precision(test_y, pred, positive_label, negative_label):
        '''
        `pred` is such that the threshold has already been applied. 
        '''
        cm = ClassiferEvalUtils.get_confusion_matrix(test_y, pred, positive_label, negative_label)
        tp = cm[0, 0]
        fp = cm[1, 0]
        return tp / (tp + fp)

    @staticmethod
    def get_accuracy(test_y, pred, positive_label, negative_label):
        '''
        `pred` is such that the threshold has already been applied. 
        '''
        cm = ClassiferEvalUtils.get_confusion_matrix(test_y, pred, positive_label, negative_label)
        return (cm[0, 0] + cm[1, 1]) / cm.sum()

    @staticmethod
    def plot_roc(test_y, pred_prob, positive_label):
        '''
        `pred_prob` is such that the threshold has NOT been applied. 
        '''
        test_y = np.where(test_y == positive_label, 1, 0)
        fpr, tpr, _ = roc_curve(test_y, pred_prob) # the last returned value are the thresholds

        auc_value = roc_auc_score(test_y, pred_prob)
        
        plt.plot(fpr, tpr, label=f"ROC curve, AUC = {auc_value:.3f}")
        
        plt.plot([0, 1], [0, 1], linestyle="--", label="")
        
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.grid(True)
        
        plt.show()

# ==========================================
# K Nearest Neighbour
# ==========================================
class KNearestNeighbourUtils:
    '''
    Target class represents positive label or label of 1. 
    '''
    @staticmethod
    def scale_data(train_df_wo_label, test_df_wo_label=None):
        '''
        Ensure no label column. 
        
        Ensure regressors in the matrix are either quantitative or categorical, ordinal. 
        
        Returns a copy of the original input df that has been transformed. 
        '''
        mean = train_df_wo_label.mean().values
        sd = np.std(train_df_wo_label, ddof=0).values
        scaler = StandardScaler()
        normalised_train_df = scaler.fit_transform(train_df_wo_label.copy())
        normalised_train_df = pd.DataFrame(normalised_train_df, columns=train_df_wo_label.columns)
        
        if test_df_wo_label is None:
            return normalised_train_df
                
        normalised_test_df = (test_df_wo_label.copy() - mean) / sd
        normalised_test_df = pd.DataFrame(normalised_test_df, columns=test_df_wo_label.columns)
        return normalised_train_df, normalised_test_df

    @staticmethod
    def train_KNN_model(train_x, train_y, n_neighbour):
        knn = KNeighborsClassifier(n_neighbors=n_neighbour)
        knn.fit(train_x, train_y)
        return knn

    @staticmethod
    def get_prediction_using_knn_model(knn_model, test_x):
        '''
        Returns probability of being the target class. 
        '''
        pred = knn_model.predict(test_x)
        return pred

    @staticmethod
    def get_predicted_probabilities_using_knn_model(knn_model, test_x, target_class):
        '''
        Returns probability of being the target class. 
        '''
        pred = knn_model.predict_proba(test_x)[:, knn_model.classes_ == target_class].flatten()
        return pred
    
    @staticmethod
    def train_and_test_different_k_for_knn(train_x, train_y, test_x, test_y, k_vals:list, target_class:int, non_target_class:int, list_eval_func:list, threshold=None):
        '''
        Results returned in the following format. 

        The columns represent the k_value and the rows represent the metric score for the value of k. 

        If `threshold` is set as None, the majority rule is used. 
        '''
        eval_res_list = np.zeros((len(list_eval_func), len(k_vals)))
        for i in range(len(k_vals)):
            trained_knn_model = KNearestNeighbourUtils.train_KNN_model(train_x, train_y, k_vals[i])
            if threshold is None:
                pred = KNearestNeighbourUtils.get_prediction_using_knn_model(trained_knn_model, test_x)
            else:
                pred = KNearestNeighbourUtils.get_predicted_probabilities_using_knn_model(trained_knn_model, test_x, target_class)
                pred = np.where(pred <= threshold, non_target_class, target_class)

            for j in range(len(list_eval_func)):
                eval_func = list_eval_func[j]
                res = eval_func(test_y, pred, target_class, non_target_class)
                eval_res_list[j, i] = res

        return eval_res_list

    @staticmethod
    def perform_n_fold_cv_for_knn(X, y, num_neighbours:int, num_folds, target_class, non_target_class, list_eval_function:list, threshold=None, random_state=1101, is_imbalanced=False):
        kf = KFold(n_splits=num_folds, shuffle=True, random_state=random_state)
        if is_imbalanced:
            kf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=random_state)
        res_vec = np.zeros((len(list_eval_function), num_folds))
        for j, (train_index, test_index) in enumerate(kf.split(X)):
            eval_res = KNearestNeighbourUtils.train_and_test_different_k_for_knn(X.iloc[train_index], y.iloc[train_index], X.iloc[test_index], y.iloc[test_index], [num_neighbours], target_class, non_target_class, list_eval_function, threshold=threshold)
            res_vec[:, j] = eval_res
        return res_vec.mean(axis=1)

# ==========================================
# Decision Tree
# ==========================================
class DecisionTreeUtils:
    '''
    Ensure that for categorical variables, if in non-string form, convert to string first, before encoding the data
    '''
    @staticmethod
    def encode_train_data(data_wo_label_col):
        # the drop_first setting here is for categorical variables and it tells us if a column is needed for the reference value or not
        # include all the columns, even if the variable is quantitative
        encoded = pd.get_dummies(data_wo_label_col, drop_first=False)
        return encoded

    @staticmethod
    def encode_test_data(test_df_no_label, encoded_train_data, fill_value=0):
        test_encoded = pd.get_dummies(test_df_no_label)
        # be default, fill_value here is NA, but we feed in 0 here if nothing is input into this function
        test_encoded = test_encoded.reindex(columns=encoded_train_data.columns, fill_value=fill_value)
        return test_encoded

    @staticmethod
    def fit_decision_tree_to_train_data(train_data_encoded_no_label, train_label, min_samples_split=None, max_depth=None, random_state=1101, show_prop=True, fig_size=(28, 14), is_plot=True):
        '''
        Ensure that the categorical variables have been converted first to strings and are encoded accordingly
        '''
        if min_samples_split is None and max_depth is None:
            raise ValueError('Input a value for max_depth or min_samples_split. ')
        
        if max_depth is None:
            decision_tree = DecisionTreeClassifier(criterion='entropy', min_samples_split=min_samples_split, random_state=random_state)
        else:
            decision_tree = DecisionTreeClassifier(criterion='entropy', max_depth=max_depth, random_state=random_state)

        decision_tree.fit(train_data_encoded_no_label, train_label)

        if is_plot:
            plt.figure(figsize=fig_size)
            plot_tree(
                decision_tree,
                feature_names=train_data_encoded_no_label.columns,
                class_names=[str(c) for c in decision_tree.classes_], # requires strings 
                filled=True, # for the colour
                rounded=True,
                fontsize=10,
                proportion=show_prop # setting this as false will allow for frequencies to be shown for all the nodes 
            )

        return decision_tree

    @staticmethod
    def predict_probability_with_decision_tree(decision_tree, encoded_test, target_class):
        return decision_tree.predict_proba(encoded_test)[:, decision_tree.classes_ == target_class].flatten()

    @staticmethod
    def predict_label_with_decision_tree(decision_tree, encoded_test):
        return decision_tree.predict(encoded_test)

    @staticmethod
    def perform_cv_for_decision_tree(encoded_x, y, max_depth=None, min_samples_split=None, threshold=0.5, target_class=None, non_target_class=None, list_eval_func:list=None, num_folds=5, random_state=1101, is_imbalanced=False):
        '''
        Ensure train and test regressor matrices are encoded. 

        Indicate the functions to use under `list_eval_func`. If left as None, by default, the accuracy function will run. 

        When multiple classes are present, leave `list_eval_func` as None. 
        '''
        kf = KFold(n_splits=num_folds, shuffle=True, random_state=random_state)
        if is_imbalanced:
            kf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=random_state)

        if list_eval_func is None:
            res = np.zeros((1, num_folds))
        else:
            res = np.zeros((len(list_eval_func) + 1, num_folds))

        is_multi_class = list_eval_func is None
        for j, (train_idx, test_idx) in enumerate(kf.split(encoded_x, y)):
            train_X = encoded_x.iloc[train_idx]
            train_Y = y.iloc[train_idx]
                
            test_X = encoded_x.iloc[test_idx]
            test_Y = y.iloc[test_idx]

            DT = DecisionTreeUtils.fit_decision_tree_to_train_data(train_X, train_Y, min_samples_split=min_samples_split, max_depth=max_depth, random_state=random_state, is_plot=False)

            if is_multi_class:
                pred = DecisionTreeUtils.predict_label_with_decision_tree(DT, test_X)
            else:
                pred = DecisionTreeUtils.predict_probability_with_decision_tree(DT, test_X, target_class)
                pred = np.where(pred <= threshold, non_target_class, target_class)

                for i in range(len(list_eval_func)):
                    func = list_eval_func[i]
                    curr_res = func(test_Y, pred, target_class, non_target_class)
                    res[i + 1, j] = curr_res

            acc = DecisionTreeUtils.get_accuracy_multi_class(test_Y, pred)
            res[0, j] = acc

        return res.mean(axis=1) # the first row is for accuracy

    @staticmethod
    def get_accuracy_multi_class(true_label, pred):
        return np.sum(true_label == pred) / len(true_label)

    @staticmethod
    def compute_base_entropy(df_col):
        '''
        Computed for the response variable. Does not change!

        It is not to choose the root node of the decision tree. This quantity here is needed to find the information gain if a split is made. 
        '''
        prop_values = df_col.value_counts(normalize=True).values
        # there can be any number of labels
        entropy = -np.sum(prop_values * np.log2(prop_values))
        return entropy


# ==========================================
# Logistic Regression
# ==========================================
class LogisticRegressionUtils:
    @staticmethod
    def convert_response_to_numeric(data, response_name, target_class):
        '''
        Returns `void`. Mutates in place. 
        '''
        data[response_name] = np.where(data[response_name] == target_class, 1, 0)

    @staticmethod
    def get_logistic_regression_model(data, formula_string):
        '''
        Ensure that the response is of numeric type. 
        '''
        model = smf.glm(
            formula=formula_string,
            data=data, 
            family=sm.families.Binomial() # the default argument is something else. The default argument for sm.families.Binomial() is already link=sm.families.links.Logit()
        ).fit()

        print(model.summary())

        return model

    @staticmethod
    def get_predictions_using_logistic_regression_model(model, test_df):
        '''
        Only 1 mode: predicted probabilities are returned
        '''
        pred = model.predict(test_df) # directly gives predicted probability
        return pred

# ==========================================
# K Means (Unsupervised learning)
# ==========================================
class KMeansUtils:
    @staticmethod
    def scale_data(train_df_wo_label, test_df_wo_label=None):
        '''
        Ensure no label column. 
    
        Ensure regressors in the matrix are non-categorical. 
    
        Returns a copy of the original input df that has been transformed. 
        '''
        mean = train_df_wo_label.mean().values
        sd = np.std(train_df_wo_label, ddof=0).values
        scaler = StandardScaler()
        normalised_train_df = scaler.fit_transform(train_df_wo_label.copy())
        normalised_train_df = pd.DataFrame(normalised_train_df, columns=train_df_wo_label.columns)
    
        if test_df_wo_label is None:
            return normalised_train_df
            
        normalised_test_df = (test_df_wo_label.copy() - mean) / sd
        normalised_test_df = pd.DataFrame(normalised_test_df, columns=test_df_wo_label.columns)
        return normalised_train_df, normalised_test_df

    @staticmethod
    def get_KMeans_model(train_regressor_matrix, k, random_state=1101, n_init=10):
        '''
        Ensure that the regressors in the matrix are scaled and quantitative. 
        '''
        k_out = KMeans(n_clusters=k, random_state=random_state, n_init=n_init).fit(train_regressor_matrix)
        return k_out

    @staticmethod
    def get_WSS_for_model(model):
        return model.inertia_

    @staticmethod
    def get_cluster_centres(model, train_regressor_matrix):
        return pd.DataFrame(model.cluster_centers_, columns=train_regressor_matrix.columns)
    
    @staticmethod
    def vary_k_and_get_WSS(train_regressor_df, max_clusters_inclusive=15, random_state=1101, n_init=10):
        '''
        Use this to select k. 

        Ensure that the regressors in the matrix are scaled and quantitative. 
        '''
        wss_vals = np.zeros(max_clusters_inclusive)
        for k in range(1, max_clusters_inclusive + 1):
            # n_init is the number of times the clustering algorithm is run for a particular value of k since different starting positions of the centroids can affect outcomes 
            k_out = KMeansUtils.get_KMeans_model(train_regressor_df, k, random_state=random_state, n_init=n_init)
            wss_vals[k - 1] = KMeansUtils.get_WSS_for_model(k_out)

        plt.figure(figsize=(5, 3))
        plt.plot(range(1, max_clusters_inclusive + 1), wss_vals, color='blue', marker='o')
        plt.xlabel('Number of clusters')
        plt.ylabel('Within sum of squares')
        plt.show()

    @staticmethod
    def view_clustering_results_in_multiple_dimensions(model, train_regressor_df):
        '''
        Shows how clusters look like in multiple dimensions. 

        Ensure that the regressors in the matrix are scaled and quantitative/categorical ordinal. 
        '''
        labels = model.fit_predict(train_regressor_df)
        label_vals = set()
        for label in labels:
            label_vals.add(label)
        num_labels = len(label_vals)
        frame_copy = train_regressor_df.copy()
        frame_copy['cluster'] = labels
        palette_colours = ["red", "blue", "green", "orange", "black"]
        sns.pairplot(
            frame_copy,
            vars=frame_copy,
            hue='cluster',
            diag_kind=None,
            palette=palette_colours[:num_labels]
        )

        plt.show()

    @staticmethod
    def view_clustering_results(model, x1_col, x2_col, x_label, y_label):
        '''
        Use when there are only 2 regressors to see cluster results. 

        Ensure regressor matrix contains scaled quantitative regressors only. 
        '''
        plt.figure(figsize=(5, 3))
        plt.scatter(x1_col, x2_col, c=model.labels_)
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.show()


# ==========================================
# Association Rules (Unsupervised learning)
# ==========================================
class AssociationRulesUtils:
    @staticmethod
    def get_transactions(df, transactions_col_name:str, sep=','):
        transactions = df[transactions_col_name].apply(
            lambda basket: [item.strip() for item in basket.split(sep)]
        ).tolist()
        return transactions

    @staticmethod
    def get_encoded_data(transations_list:list):
        '''
        Use `get_transactions` to get the transactions as a list and pass it into this function to get the encoded matrix
        '''
        te = TransactionEncoder()
        basket_array = te.fit(transations_list).transform(transations_list)
        basket = pd.DataFrame(
            basket_array,
            columns=te.columns_
        )
        return basket

    @staticmethod
    def get_frequent_itemsets(encoded_df, min_support, sort_by:str=None, is_ascending=False):
        frequent_itemsets = apriori(encoded_df, min_support=min_support, use_colnames=True)
        if sort_by is not None:
            frequent_itemsets = frequent_itemsets.sort_values(sort_by, ascending=is_ascending)
        return frequent_itemsets

    @staticmethod
    def filter_frequent_itemsets_by_length(frequent_itemsets_df, itemset_size, col_name='itemsets', sort_by:str=None, is_ascending=True):
        filtered_res = frequent_itemsets_df[frequent_itemsets_df[col_name].apply(len) == itemset_size]
        if sort_by is not None:
            filtered_res = filtered_res.sort_values(sort_by, ascending=is_ascending)
        return filtered_res

    @staticmethod
    def get_metrics_for_itemset(frequent_itemsets_df, metric='confidence', threshold=0.01, sort_by=None, is_ascending=False, keep_cols=('rule', 'support', 'confidence', 'lift', 'leverage')):
        '''
        Retrieve the `frequent_itemsets_df` based on some minimum support using the function `get_frequent_itemsets` first

        The `metric` argument is for choosing the column in the returned metrics dataframe will be filtered by, using `threshold`, as input into the function. 
        '''
        rules = association_rules(frequent_itemsets_df, metric=metric, min_threshold=threshold)

        rules["antecedents_text"] = rules["antecedents"].apply(
            lambda x: ", ".join(sorted(list(x)))
        )
        rules["consequents_text"] = rules["consequents"].apply(
            lambda x: ", ".join(sorted(list(x)))
        )

        rules["rule"] = (
            rules["antecedents_text"] 
            + " → " 
            + rules["consequents_text"]
        )

        if sort_by is not None:
            rules = rules.sort_values(sort_by, ascending=is_ascending)

        keep_cols = list(keep_cols)
        rules = rules[keep_cols]
        return rules 