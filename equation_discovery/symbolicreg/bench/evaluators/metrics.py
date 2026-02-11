import sympy
import numpy as np

from .utils import sympy2zss_module, compute_distance


N = sympy.Symbol('N')
Q = sympy.Symbol('Q')
Ef = sympy.Symbol('E')
q2 = sympy.Symbol('q')
alpha = sympy.Symbol('alpha')
beta = sympy.Symbol('beta')
gamma = sympy.Symbol('gamma')
lam = sympy.Symbol('lambda')
I = sympy.Symbol('I')
E = sympy.Symbol('E')
locals={"N": N, "Q": Q, "Ef": Ef, "q2": q2, "gamma": gamma, "alpha": alpha, "beta": beta, "I": I, "lambda": lam, "E": E}

def compute_normalized_edit_distance(guess_eq_text, gt_eq_text):
    guess_eq_text = guess_eq_text.replace("π", "pi").replace("ε", "epsilon").replace("·", "*")
    eq_sympy = sympy.sympify(guess_eq_text, locals=locals)
    eq_sympy = eq_sympy.subs(sympy.pi, sympy.pi.evalf()).evalf().factor().simplify().subs(1.0, 1)
    eq_sympy = sympy.sympify(str(eq_sympy), locals=locals)

    true_eq_sympy = sympy.sympify(gt_eq_text, locals=locals)
    true_eq_sympy = true_eq_sympy.subs(sympy.pi, sympy.pi.evalf()).evalf().factor().simplify().subs(1.0, 1)
    true_eq_sympy = sympy.sympify(str(true_eq_sympy), locals=locals)

    eq_tree = sympy2zss_module(eq_sympy)
    gt_eq_tree = sympy2zss_module(true_eq_sympy)

    edit_dist = compute_distance(eq_tree, gt_eq_tree, normalizes=True)
    
    return edit_dist

def transform_eq(eq_data, input_var_index=1):
    left, right = eq_data['symbols'][0].strip("$").strip("\\"), eq_data['eq_str'].strip()
    input_names = list(eq_data['vars'].keys())
    try:
        eq = sympy.Eq(sympy.sympify(left, locals=locals), sympy.sympify(right, locals=locals))
        input_symbols = [sympy.Symbol(k.strip("$").strip("\\")) for i, k in enumerate(eq_data['symbols'].items()) if "constant" not in eq_data['symbols_descs'][i].lower()]
        new_formula = sympy.solve(eq, input_symbols[input_var_index])[0]
        new_formula_text = list(eq_data['vars'].keys())[input_var_index] + "=" + str(new_formula)
        eq_data["new_formula"] = new_formula_text
        return {
            "formula": new_formula_text,
            "vars": dict(**eq_data["output"], **{k: v for k, v in eq_data['vars'].items() if k != input_names[0]}),
            "output": {input_names[0]: eq_data["vars"][input_names[0]]},
            "vars_desc": eq_data["vars_desc"]
        }
    except Exception as e:
        print(left, right)
        print(e)
        return None
    
def mse(samples, equation):
    inputs, outputs = samples[:, 1:], samples[:, 0]
    y_pred = equation(inputs)
    return np.mean((y_pred - outputs) ** 2)

def nmse_sqout(samples, equation):
    inputs, outputs = samples[:, 1:], samples[:, 0]
    y_pred = equation(inputs)
    return np.mean((y_pred - outputs) ** 2 / np.abs(outputs)**2)

def nmse_mulpredout(samples, equation):
    inputs, outputs = samples[:, 1:], samples[:, 0]
    y_pred = equation(inputs)
    return np.mean((y_pred - outputs) ** 2 / (np.abs(y_pred) * np.abs( outputs)))