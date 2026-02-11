from .base import BaseSearcher
from ..dataclasses import Equation, SEDTask
from pysr import PySRRegressor

custom_loss = """
function eval_loss(tree, dataset::Dataset{T,L}, options)::L where {T,L}
    prediction, flag = eval_tree_array(tree, dataset.X, options)
    if !flag
        return L(Inf)
    end
    return sum( (1000 .* (prediction .- dataset.y) ) .^ 2) / dataset.n
end
"""


class PySRSearcher(BaseSearcher):
    def __init__(self, niterations, early_stopping_condition=None, tempdir="logs/pysr_runs", max_num_datapoints=2000) -> None:
        super().__init__()
        self.niterations = niterations
        self.early_stopping_condition=early_stopping_condition
        self.log_path = tempdir
        self.max_num_datapoints = max_num_datapoints

    def discover(self, task: SEDTask, ood_data=None):
        """Discover equations for the task. ood_data is accepted but not used in PySR."""
        data = task.samples
        
        model = PySRRegressor(
            niterations=self.niterations,
            timeout_in_seconds=360,
            ncycles_per_iteration=550,
            # ncycles_per_iteration=5,
            populations=15,
            population_size=33,
            maxsize=30,
            binary_operators=["+", "*", "-", "/", "^"],
            unary_operators=[
                "exp",
                "log",
                "sqrt",
                "sin",
                "cos",
            ],
            loss_function=custom_loss,
            early_stop_condition=f"f(loss, complexity) = (loss < {format(float(self.early_stopping_condition), 'f')})"
            if self.early_stopping_condition
            else None,
            verbosity=0,
            temp_equation_file=True,
            tempdir=self.log_path,
            delete_tempfiles=True,
            weight_randomize=0.1,
            nested_constraints={
                "sin": {"sin": 0, "cos": 0},
                "cos": {"sin": 0, "cos": 0},
                "exp": {"exp": 0, "log": 0},
                "log": {"exp": 0, "log": 0},
                "sqrt": {"sqrt": 0},
            },
            constraints={
                "sin": 10,
                "cos": 10,
                "exp": 20,
                "log": 20,
                "sqrt": 20,
                "pow": (-1, 20),
            },
        )


        X, y = data[:self.max_num_datapoints, 1:], data[:self.max_num_datapoints, 0]
        y = y.reshape(-1, 1)
        model.fit(X, y)

        best_equation = Equation(
            symbols=None,
            symbol_descs=None,
            symbol_properties=None,
            expression=str(model.sympy()),
            sympy_format=model.sympy(),
            lambda_format=model.predict
        )

        # return {
        #     "equations": [best_equation],
        #     "aux": model
        # }

        pysr_score = None
        for i, row in model.equations_.iterrows():
            # print(str(row.equation))
            if row.equation == best_equation.expression:
                pysr_score = row.score
                break

        return [best_equation], [{"pysr_score": pysr_score}]        

    def __str__(self):
        return "pysr"