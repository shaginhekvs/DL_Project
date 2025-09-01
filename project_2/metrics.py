class Metric(object):
    """Base class to create global metrics.
    All metrics inherit from this class and must have
    the reset(), add() and value() methods implemented.

    Parameters
    ----------

    Returns
    -------

    
    """

    def __init__(self):
        super().__init__()
        self.accumulator = 0
        self.count_examples = 0

    def reset(self, *args, **kwargs):
        """

        Parameters
        ----------
        *args :
            
        **kwargs :
            

        Returns
        -------

        
        """
        raise NotImplementedError

    def add(self, *args, **kwargs):
        """

        Parameters
        ----------
        *args :
            
        **kwargs :
            

        Returns
        -------

        
        """
        raise NotImplementedError

    def value(self, *args, **kwargs):
        """

        Parameters
        ----------
        *args :
            
        **kwargs :
            

        Returns
        -------

        
        """
        raise NotImplementedError


class Accuracy(Metric):
    """Compute the accuracy of prediction tensor wrt target tensor."""

    def __init__(self):
        super().__init__()

    def reset(self):
        """Reset the metric to base state."""
        self.accumulator = 0
        self.count_examples = 0

    def add(self, prediction, target):
        """

        Parameters
        ----------
        prediciton :
            Prediction tensor
        target :
            Target tensor
        prediction :
            

        Returns
        -------

        
        """
        if len(prediction.data.shape) >= 2 and prediction.data.shape[1] > 1:
            prediction_t = prediction.data.argmax(1).float()
        else:
            prediction_t = ((prediction.data) > 0.5).float()
        # print('P', prediction_t.shape,prediction.data.shape)


        if len(target.data.shape) >= 2 and target.data.shape[1] > 1:
            target_t = target.data.argmax(1).float()
        else:
            target_t = target.data.float()
        # print('T', target_t.shape,target.data.shape)

        metric = (prediction_t == target_t).sum().item()
        self.accumulator += metric
        self.count_examples += prediction.data.shape[0]

        return metric / prediction.data.shape[0]

    def value(self):
        """Returns the value of the accuracy. 1=> 100% accuracy."""
        return (self.accumulator / self.count_examples)


class Accumulator(Metric):
    """Class to individually accumulate the accuracy values."""

    def __init__(self):
        super().__init__()

    def reset(self):
        """ """
        self.accumulator = 0
        self.count_examples = 0

    def add(self, value):
        """

        Parameters
        ----------
        value :
            Value to add to the accumulated value.

        Returns
        -------

        
        """
        self.accumulator += value
        self.count_examples += 1

        return value

    def value(self):
        """Average of the accumulated value over all the samples"""
        return (self.accumulator / self.count_examples)
