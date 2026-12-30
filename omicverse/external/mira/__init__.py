import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

import omicverse.external.mira.tools as tl
import omicverse.external.mira.topic_model as topics
import omicverse.external.mira.pseudotime as time
import omicverse.external.mira.adata_interface.utils as utils
import omicverse.external.mira.preferences as pref
import omicverse.external.mira.rp_model as rp
import omicverse.external.mira.plots as pl
from omicverse.external.mira import datasets as datasets

__version__ = "2.1.1"

import logging
logging.basicConfig(level= logging.INFO)
