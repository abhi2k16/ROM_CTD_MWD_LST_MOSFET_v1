#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d
from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.gaussian_process import GaussianProcessRegressor
# from sklearn.gaussian_process.kernels import RBF
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import PolynomialFeatures
import joblib
#%%
import json
def bayesian_ridge_to_json(model, filename):
    output = {
        'coeff': list(model.coef_),
        'intercept': model.intercept_,
        'sigma': [list(ss) for ss in reg_model.sigma_],
        'alpha': model.alpha_,
        }
    with open(filename, 'w') as fileh:
        json.dump(output, fileh)
#%%
if __name__ == '__main__':
    data = pd.read_csv('LHS_results.csv')
    
    factors = ['P_mosfet', 'V_annulus', 'T_ambient']
    X = data[factors]
    y = data['T_Die'] - data['T_ambient']
    
    #noise_amp = 0.0
    noise_amp = 0.05
    # noise_amp = 0.1
    #model = 'linear'
    model = 'quad_all'
    # model = 'quad_P_mosfet'
    
    # Add noise
    np.random.seed(0)
    # y = y + np.random.normal(loc=0, scale=1, size=y.shape)
    for colname in X.columns:
        for i in range(X[colname].shape[0]):
            sigma = noise_amp*X.loc[i, colname]
            X.at[i, colname] = X.loc[i, colname] + np.random.normal(loc=0, scale=sigma)
    
    if model == 'quad_all':
        # Second order features
        poly = PolynomialFeatures(2)
        X = pd.DataFrame(poly.fit_transform(X), columns=list(poly.get_feature_names_out(factors)))
        X = X.drop(columns=['1'])
    elif model == 'quad_P_mosfet':
        # Second order only in P_mosfet
        X = X.assign(**{'P_mosfet^2': lambda row: row.P_mosfet**2})
    else:
        pass

    # x_label = 'P_mosfet'
    # y_label = 'T_ambient'
    # z_label = '$\Delta$T_mosfet'
    # fig = plt.figure()
    # ax = fig.add_subplot(projection='3d')
    # ax.scatter(X[x_label], X[y_label], y, c=y)
    # ax.set_xlabel(x_label)
    # ax.set_ylabel(y_label)
    # ax.set_zlabel(z_label)
    # fig.savefig('LHS_scatter3d_'+x_label+'_'+y_label+'.png', dpi=300)
    # # plt.show()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
    # i_train = (X['P_mosfet'] <= 3.5).array
    # i_test = ~i_train
    # X_train, X_test, y_train, y_test = X[i_train], X[i_test], y[i_train], y[i_test]

    reg_model = BayesianRidge(tol=1e-6, fit_intercept=True, compute_score=True)
    if model == 'quad_all':
        reg_model.set_params(alpha_init=1, lambda_init=1e-3)
    reg_model.fit(X_train, y_train)

    y_pred = reg_model.predict(X_test)
    
    scores = {'train': reg_model.score(X_train, y_train), 'test': reg_model.score(X_test, y_test)}
    print('R^2 scores:', scores)

    y_plot, y_plot_std = reg_model.predict(X, return_std=True)
    
    joblib.dump(reg_model, 'reg_model_'+model+'_noise_{}.joblib'.format(str(noise_amp).replace('.','d')))
    bayesian_ridge_to_json(reg_model, 'reg_model_'+model+'_noise_{}.json'.format(str(noise_amp).replace('.','d')))

    
    feat = 'P_mosfet'
    i_sort = X[feat].argsort()

    fig, ax = plt.subplots()
    ax.plot(X_train[feat], y_train, 'o', label='Training set')
    ax.plot(X_test[feat], y_test, 'o', label='Testing set')
    ax.plot(X[feat].iloc[i_sort], y_plot[i_sort], color='red', label='Prediction mean')
    ax.fill_between(X[feat].iloc[i_sort], (y_plot - y_plot_std)[i_sort], (y_plot + y_plot_std)[i_sort],
                    color='pink', alpha=0.5, label='Prediction $\pm$ std')
    # ax.errorbar(X[feat], y_plot, y_plot_std, fmt='o', markerfacecolor='none', label='Prediction mean $\pm$ std')
    ax.legend()
    ax.set_xlabel('P_mosfet, Power dissipation (W)')
    ax.set_ylabel('$\Delta$T_mosfet, Temperature rise (C)')
    fig.savefig('LHS_fit_'+model+'_noise_'+str(noise_amp).replace('.','d')+'.png',
                dpi=300, bbox_inches='tight')

# %%
