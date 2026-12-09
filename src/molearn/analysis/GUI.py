# Copyright (c) 2021 Venkata K. Ramaswamy, Samuel C. Musson, Chris G. Willcocks, Matteo T. Degiacomi
#
# Molearn is free software ;
# you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation ;
# either version 2 of the License, or (at your option) any later version.
# molearn is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY ;
# without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with molearn ;
# if not, write to the Free Software Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307 USA.
#
# Author: Matteo Degiacomi

import time
import pickle
from IPython import display

import numpy as np
import MDAnalysis as mda

import warnings
warnings.filterwarnings("ignore")

from ipywidgets import Layout
from ipywidgets import widgets
from ipywidgets import interact
from tkinter import Tk, filedialog
import plotly.graph_objects as go
import nglview as nv

from .analyser import MolearnAnalysis
from .path import oversample, pullback_oversample, get_path_aggregate, get_point_index
from ..utils import as_numpy


class MolearnGUI:
    '''
    This class produces an interactive visualisation for data stored in a
    :func:`MolearnAnalysis <molearn.analysis.MolearnAnalysis>` object,
    viewable within a Jupyter notebook.

    Clicking on the latent space places waypoints, which are connected by a
    path. The path follows straight lines, sampled either at regular
    intervals in the latent space ("Euclidean") or so that consecutive decoded
    structures are separated by the same dRMSD ("Pull-back"), or it is found
    by an A* search on the displayed surface ("A*"). Three controls tune the
    A* search:

    * "steepness" sets how much the values of the surface weigh against the
      length of the path. With 0 the surface is ignored, and the path is the
      shortest one.
    * "follow" selects whether the path favours low or high values of the
      surface.
    * "length" selects how the length of a path is measured, i.e. as a
      distance in the latent space ("latent distance"), or as the structural
      change between the conformations decoded along it ("pull-back (dRMSD)",
      see :func:`pullback_step_lengths <molearn.analysis.path.pullback_step_lengths>`).
      The first time the latter is selected, the structures decoded on the
      grid are compared with their neighbours, which may take a while on a
      large grid (a progress bar is shown). The result is kept in
      the :func:`MolearnAnalysis <molearn.analysis.MolearnAnalysis>` object,
      and in a saved state.
    '''
    
    def __init__(self, MA=None):
        '''
        :param MA: Either :func:`MolearnAnalysis <molearn.analysis.MolearnAnalysis>` instance, or None (default). If None an empty GUI will be produced.
        '''
 
        if not isinstance(MA, MolearnAnalysis) and MA is not None:
            raise TypeError(f'Expecting an MolearnAnalysis instance, {type(MA)} found')
        else:
            self.MA = MA

        self.waypoints = []  # collection of all saved waypoints
        self.samples = []    # collection of all calculated sampling points
        self.container = None  # top-level widget, displayed once and refilled by run()
        
        self.run()

    def _update_pdb_button(self):
        '''
        enable the Save PDB button only when there are structures to save
        '''

        if self.MA is None or len(self.samples) == 0:
            self.button_pdb.disabled = True
        else:
            self.button_pdb.disabled = False

    def _ask_filename(self, save, extension, label):
        '''
        open a file dialog, and return the selected file name (empty if cancelled)

        :param bool save: if True, ask for a file to write, otherwise for a file to read
        :param str extension: default file extension
        :param str label: file type description shown in the dialog
        '''

        root = Tk()
        root.withdraw()                                        # Hide the main window.
        root.call('wm', 'attributes', '.', '-topmost', True)   # Raise the root to the top of all windows.

        # file dialogs filter on a pattern, e.g. "*.p", and not on a bare extension
        filetypes = [(label, "*." + extension), ("all files", "*")]

        if save:
            fname = filedialog.asksaveasfilename(defaultextension="." + extension, filetypes=filetypes)
        else:
            fname = filedialog.askopenfilename(defaultextension="." + extension, filetypes=filetypes)

        root.destroy()

        # a cancelled dialog returns either an empty string or an empty tuple
        if not fname:
            return ""

        return fname
     
    def update_trails(self):
        '''
        update latent space representation with interpolation points
        '''

        try:
            crd = self.get_samples(self.mybox.value, self.samplebox.value, self.drop_path.value,
                                   self.slider_steepness.value, self.drop_prefer.value, self.drop_length.value)
        except ValueError:
            # no valid path can be defined: nothing to show, and nothing to save
            crd = np.empty((0, 2))

        self.samples = crd.copy()
        self._update_pdb_button()

        # update latent space plot (the path is the last trace)
        self.latent.data[-1].x = self.samples[:, 0]
        self.latent.data[-1].y = self.samples[:, 1]
        
        self.latent.update()
    
    def on_click(self, trace, points, selector):
        '''
        add a waypoint at the position of a mouse click. The waypoint is placed
        on the surface, also if the click lands on a marker (a datapoint, or a point of the path)
        '''
        
        with self.output:
            if len(points.xs) == 0:
                return

            x = points.xs[0]
            y = points.ys[0]

            # a click on a marker returns the position of the marker: the centre of the grid cell beneath it is taken instead
            surface = self.latent.data[0]
            if trace is not surface:
                xvals = np.asarray(surface.x)
                yvals = np.asarray(surface.y)
                idx = get_point_index([x, y], xvals, yvals)
                x = xvals[idx[0]]
                y = yvals[idx[1]]

            # add new waypoint to list
            pt = np.array([[x, y]])
        
            if len(self.waypoints) == 0:
                self.waypoints = pt    
            else:
                self.waypoints = np.concatenate((self.waypoints, pt))
                
            # update textbox (triggering update of 3D representation)
            try:
                pt = self.waypoints.flatten().round(decimals=4).astype(str)
                # pt = np.array([self.latent.data[3].x, self.latent.data[3].y]).T.flatten().round(decimals=4).astype(str)
                self.mybox.value = " ".join(pt)
            except Exception:
                return

        self.update_trails()    
        
    def grid_step_lengths(self):
        '''
        :return: structural change (dRMSD) associated with the steps between neighbouring cells of the grid of the surface. It is calculated the first time it is requested, while a progress bar is shown.
        '''

        def report(done, total):
            self.progress.max = total
            self.progress.value = done

        # the bar is shown only if the lengths are yet to be calculated
        if not hasattr(self.MA, "step_lengths"):
            self.progress.value = 0
            self.progress.layout.display = "flex"

        try:
            step_lengths = self.MA.scan_pullback_lengths(progress=report)[0]
        finally:
            self.progress.layout.display = "none"

        return step_lengths

    def get_samples(self, mybox, samplebox, path, steepness=2.0, prefer="low", length="latent"):
        '''
        provide a trail of point between list of waypoints, either connected
        on a straight line, along the decoder pull-back arc length, or via a
        shortest path calculated with the A* algorithm

        :param str mybox: waypoints, as a list of numbers separated by spaces
        :param samplebox: number of points to add between consecutive waypoints (unused by A*)
        :param str path: how waypoints are connected, either "Euclidean", "Pull-back" or "A*"
        :param float steepness: only used by A*, how much a path should deviate from the shortest route to cross favourable regions of the surface
        :param str prefer: only used by A*, "low" if paths should follow low values of the surface, "high" if they should follow high ones
        :param str length: only used by A*, how the length of a path is measured. "latent" for distances in the latent space, "pull-back" for the structural change (dRMSD between the structures decoded at consecutive grid cells). With "pull-back" and a steepness of 0, the path approximates a geodesic of the pull-back metric of the decoder.
        :return: Nx2 array of latent space coordinates (empty if there are no waypoints)
        :raises ValueError: if the waypoints, the sampling, or the path cannot be defined
        '''
        try:
            crd = np.array(mybox.split()).astype(float)
            crd = crd.reshape((int(len(crd)/2), 2))
        except ValueError as e:
            raise ValueError("Cannot define sampling points") from e

        # no waypoints, no path
        if len(crd) == 0:
            return crd
    
        if path == "A*":
            # connect points via A*
            try:
                landscape = self.latent.data[0].z
                if length == "pull-back":
                    step_lengths = self.grid_step_lengths()
                else:
                    step_lengths = None

                crd = get_path_aggregate(crd, np.asarray(landscape).T, self.MA.xvals, self.MA.yvals,
                                         steepness=steepness, prefer=prefer, step_lengths=step_lengths)
            except Exception as e:
                raise ValueError(f"Cannot define sampling points: path finding failed. {e}") from e

        elif path == "Pull-back":
            # connect points along the decoder pull-back arc length
            try:
                # the decoder may return more atoms than the molecule has: only those of the molecule are considered
                crd = pullback_oversample(crd, int(samplebox),
                                          network=self.MA.network,
                                          stdval=self.MA.stdval,
                                          n_atoms=self.MA.n_atoms)
            except Exception as e:
                raise ValueError(f"Cannot define sampling points: pullback_oversample failed. {e}") from e

        else:
            # connect points via straight line
            try:  
                crd = oversample(crd, pts=int(samplebox))
            except Exception as e:
                raise ValueError(f"Cannot define sampling points: oversample failed. {e}") from e

        return crd
        
    def interact_3D(self, mybox, samplebox, path, steepness, prefer, length):
        '''
        generate and display proteins according to latent space trail
        ''' 

        try:
            crd = self.get_samples(mybox, samplebox, path, steepness, prefer, length)
        except ValueError:
            crd = np.empty((0, 2))

        self.samples = crd.copy()
        self._update_pdb_button()

        if self.MA is None or len(crd) == 0:
            return

        crd = crd.reshape((1, len(crd), 2))
        
        # generate structures along path
        t = time.time()
        gen = self.MA.generate(crd)
        print(f'{crd.shape[1]} struct. in {time.time()-t:.4f} sec.')

        # display generated structures
        self.mymol.load_new(gen)
        view = nv.show_mdanalysis(self.mymol)
        view.add_representation("spacefill")
        # view.add_representation("cartoon")
        display.display(view)

    def drop_background_event(self, change):
        '''
        control colouring style of latent space surface
        ''' 
        
        if "custom" in change.new:
            mykey = change.new.split(":")[1]
        else:
            mykey = change.new
   
        try:
            data = self.MA.surfaces[mykey]
        except KeyError as e:
            print(f"{e}")
            return
   
        if np.abs(np.max(data) - np.min(data)) < 100:
            self.range_slider.readout_format = '.1f'
        else:         
            self.range_slider.readout_format = 'd'
        
        self.latent.data[0].z = data
        
        # step below necessary to avoid situations whereby temporarily min>max
        try:
            self.latent.data[0].zmin = np.min(data)
            self.latent.data[0].zmax = np.max(data)
            self.range_slider.min = np.min(data)
            self.range_slider.max = np.max(data)
        except Exception:
            self.latent.data[0].zmax = np.max(data)
            self.latent.data[0].zmin = np.min(data)
            self.range_slider.max = np.max(data)
            self.range_slider.min = np.min(data)
                
        self.range_slider.value = (np.min(data), np.max(data))
        
        self.update_trails()

    def show_datasets(self, selected):
        '''
        display the selected datasets in the latent space, and hide all others

        :param list selected: names of the datasets to display
        '''

        with self.latent.batch_update():
            for name in self.dataset_traces:
                trace = self.latent.data[self.dataset_traces[name]]

                if name not in selected:
                    trace.visible = False
                    continue

                # a dataset is projected the first time it is displayed
                if name not in self.datasets_projected:
                    try:
                        data = as_numpy(self.MA.get_encoded(name))
                    except (KeyError, ValueError, AttributeError) as e:
                        print(f"{e}")
                        continue

                    trace.x = data[:, 0].flatten()
                    trace.y = data[:, 1].flatten()
                    self.datasets_projected.append(name)

                trace.visible = True

    def selected_datasets(self):
        '''
        :return: list with the names of the datasets which checkbox is ticked
        '''

        selected = []
        for name in self.dataset_checkboxes:
            if self.dataset_checkboxes[name].value:
                selected.append(name)

        return selected

    def select_datasets_event(self, change):
        '''
        control which datasets are displayed
        '''
        with self.output:
            self.show_datasets(self.selected_datasets())

    def drop_path_event(self, change):
        '''
        control way paths are looked for
        '''
        
        # sampling only applies to interpolations; steepness, preference and length measure only to A*
        if change.new == "A*":
            self.samplebox.disabled = True
            self.slider_steepness.disabled = False
            self.drop_prefer.disabled = False
            # the pull-back metric requires a network
            if self.MA is None:
                self.drop_length.disabled = True
            else:
                self.drop_length.disabled = False
        else:
            self.samplebox.disabled = False
            self.slider_steepness.disabled = True
            self.drop_prefer.disabled = True
            self.drop_length.disabled = True
            
        self.update_trails()

    def path_settings_event(self, change):
        '''
        update trails upon change of the A* settings (steepness, preference for low or high values, and measure of length)
        '''

        self.update_trails()

    def range_slider_event(self, change):
        '''
        update surface colouring upon manipulation of range slider
        '''
        
        self.latent.data[0].zmin = change.new[0]
        self.latent.data[0].zmax = change.new[1]
        self.latent.update()

    def trail_update_event(self, change):
        '''
        update trails (waypoints and way they are connected)
        '''

        try:
            crd = np.array(self.mybox.value.split()).astype(float)
            crd = crd.reshape((int(len(crd)/2), 2))
            self.waypoints = crd.copy()
        except ValueError:
            # text box content is not a list of 2D coordinates: keep the known waypoints
            pass

        self.update_trails()

    def button_pdb_event(self, check):
        '''
        save PDB file corresponding to the interpolation shown in the 3D view
        '''

        with self.output:
            fname = self._ask_filename(save=True, extension="pdb", label="PDB file")
            if fname == "":
                return

            try:
                crd = self.get_samples(self.mybox.value, self.samplebox.value, self.drop_path.value,
                                       self.slider_steepness.value, self.drop_prefer.value, self.drop_length.value)
            except ValueError:
                crd = np.empty((0, 2))

            self.samples = crd.copy()
            self._update_pdb_button()

            if self.MA is None or len(crd) == 0:
                return

            crd = crd.reshape((1, len(crd), 2))
            self.write_pdb(fname, crd)

    def write_pdb(self, fname, crd):
        '''
        generate the structures associated with a path, and save them as a multiPDB file

        :param str fname: name of the PDB file to write
        :param numpy.array crd: latent space coordinates, as a 1xNx2 array
        '''

        gen = self.MA.generate(crd)
        self.mymol.load_new(gen)
        protein = self.mymol.select_atoms("all")

        with mda.Writer(fname, protein.n_atoms) as W:
            for ts in self.mymol.trajectory:
                W.write(protein)

    def button_save_state_event(self, check):
        '''
        save class state
        '''
        with self.output:
            fname = self._ask_filename(save=True, extension="p", label="pickle file")
            if fname == "":
                return

            self.save_state(fname)

    def save_state(self, fname):
        '''
        save the :func:`MolearnAnalysis <molearn.analysis.MolearnAnalysis>` object
        and the waypoints in a pickle file, readable with :func:`load_state <molearn.analysis.MolearnGUI.load_state>`

        :param str fname: name of the pickle file to write
        '''

        with open(fname, "wb") as f:
            pickle.dump((self.MA, self.waypoints), f)

    def button_load_state_event(self, check):
        '''
        load class state
        '''
        with self.output:
            fname = self._ask_filename(save=False, extension="p", label="pickle file")
            if fname == "":
                return

            self.load_state(fname, redraw=False)

        # the interface is rebuilt outside the output area it is about to replace
        self.run()

    def load_state(self, fname, redraw=True):
        '''
        load a state saved with :func:`save_state <molearn.analysis.MolearnGUI.save_state>`.
        Only load state files from a trusted source, given that unpickling a file can execute arbitrary code.

        :param str fname: name of the pickle file to read
        :param bool redraw: if True (default), rebuild the interface with the loaded state
        '''

        try:
            with open(fname, "rb") as f:
                MA, waypoints = pickle.load(f)
        except Exception as e:
            raise Exception(f"Cannot load state file. {e}") from e

        if not isinstance(MA, MolearnAnalysis):
            raise TypeError(f'Expecting a MolearnAnalysis instance in state file, {type(MA)} found')

        self.MA = MA
        self.waypoints = waypoints
        self.samples = []

        if redraw:
            self.run()

    #####################################################

    def run(self):
        self.output = widgets.Output()

        # shown while pull-back lengths are calculated on the grid
        self.progress = widgets.IntProgress(value=0, min=0, max=1, description="pull-back lengths:",
                                            style={"description_width": "initial"},
                                            layout=Layout(display="none", width="auto"))

        # create an MDAnalysis instance of input protein (for viewing purposes)
        if hasattr(self.MA, "mol"):
            self.MA.mol.write_pdb("tmp.pdb", conformations=[0], split_struc=False)
            self.mymol = mda.Universe('tmp.pdb')
        
        ### MENU ITEMS ###
        
        # surface representation dropdown menu
        options = []
        if self.MA is not None:
            for f in list(self.MA.surfaces):
                options.append(f)

        if len(options)>0:
            val = options
        else:
            val = ["none"]

        self.drop_background = widgets.Dropdown(
            options=val,
            value=val[0],
            description='Surf.:',
            layout=Layout(flex='1 1 0%', width='auto'))

        if len(options) == 0:
            self.drop_background.disabled = True
        
        self.drop_background.observe(self.drop_background_event, names='value')

        # datasets selector: one checkbox per dataset, so that any number of datasets (including none) can be displayed
        options2 = []
        if self.MA is not None:
            for f in list(self.MA._datasets):
                if "grid_" not in f:
                    options2.append(f)

        self.dataset_checkboxes = {}  # dataset name -> checkbox controlling its display
        for name in options2:
            checkbox = widgets.Checkbox(value=True, description=name, indent=False,
                                        layout=Layout(width='auto'))
            checkbox.observe(self.select_datasets_event, names='value')
            self.dataset_checkboxes[name] = checkbox

        self.select_datasets = widgets.VBox(list(self.dataset_checkboxes.values()))

        self.fold_datasets = widgets.Accordion(children=[self.select_datasets])
        self.fold_datasets.set_title(0, 'Datasets')

        # pathfinder method dropdown menu
        self.drop_path = widgets.Dropdown(
            options=["Euclidean", "Pull-back", "A*"],
            value="Euclidean",
            description='Path:',
            layout=Layout(flex='1 1 0%', width='auto'))

        self.drop_path.observe(self.drop_path_event, names='value')

        # A* settings: how far a path may stray from the shortest route to cross favourable regions
        self.slider_steepness = widgets.FloatSlider(
            value=2.0, min=0.0, max=10.0, step=0.5,
            description='steepness:',
            disabled=True,
            continuous_update=False,
            readout_format='.1f', layout=Layout(flex='1 1 0%', width='auto'))

        self.slider_steepness.observe(self.path_settings_event, names='value')

        # A* settings: whether paths follow low or high values of the surface
        self.drop_prefer = widgets.Dropdown(
            options=[("low values", "low"), ("high values", "high")],
            value="low",
            description='follow:',
            disabled=True,
            layout=Layout(flex='1 1 0%', width='auto'))

        self.drop_prefer.observe(self.path_settings_event, names='value')

        # A* settings: whether the length of a path is measured in the latent space, or as structural change
        self.drop_length = widgets.Dropdown(
            options=[("latent distance", "latent"), ("pull-back (dRMSD)", "pull-back")],
            value="latent",
            description='length:',
            disabled=True,
            layout=Layout(flex='1 1 0%', width='auto'))

        self.drop_length.observe(self.path_settings_event, names='value')

        # text box holding current coordinates
        self.mybox = widgets.Textarea(placeholder='coordinates',
                                 description='crds:',
                                 disabled=False, layout=Layout(flex='1 1 0%', width='auto'))

        self.mybox.observe(self.trail_update_event, names='value')

        # text box holding number of sampling points
        self.samplebox = widgets.Text(value='10',
                                 description='sampling:',
                                 disabled=False, layout=Layout(flex='1 1 0%', width='auto'))

        self.samplebox.observe(self.trail_update_event, names='value')

        # button to save PDB file
        self.button_pdb = widgets.Button(
            description='Save PDB',
            disabled=True, layout=Layout(flex='1 1 0%', width='auto'))

        self.button_pdb.on_click(self.button_pdb_event)

        # button to save state file
        self.button_save_state = widgets.Button(
            description='Save state',
            disabled=False, layout=Layout(flex='1 1 0%', width='auto'))

        self.button_save_state.on_click(self.button_save_state_event)

        # button to load state file
        self.button_load_state = widgets.Button(
            description='Load state',
            disabled=False, layout=Layout(flex='1 1 0%', width='auto'))

        self.button_load_state.on_click(self.button_load_state_event)

        # latent space range slider
        self.range_slider = widgets.FloatRangeSlider(
            description='cmap range:',
            disabled=True,
            continuous_update=False,
            orientation='horizontal',
            readout=True,
            readout_format='.1f', layout=Layout(flex='1 1 0%', width='auto'))

        self.range_slider.observe(self.range_slider_event, names='value')

        if self.MA is None:
            self.button_save_state.disabled = True
            self.button_pdb.disabled = True
            
        if len(self.waypoints) == 0:
            self.button_pdb.disabled = True
  
        ### LATENT SPACE REPRESENTATION ###

        # surface 
        if len(options)>0:
            sc = self.MA.surfaces[options[0]]
        else:
            sc = []

        self.latent = go.FigureWidget()

        if len(sc)>0:
            self.latent.add_heatmap(x=self.MA.xvals, y=self.MA.yvals, z=sc, zmin=np.min(sc), zmax=np.max(sc),
                            colorscale='viridis', name="latent_space")   
            # plot1 = go.Heatmap(x=self.MA.xvals, y=self.MA.yvals, z=sc, zmin=np.min(sc), zmax=np.max(sc),
            #                 colorscale='viridis', name="latent_space")   
        else:

            if self.MA is not None:
                self.MA.setup_grid(samples=50)
                xvals, yvals = self.MA.xvals, self.MA.yvals
            else:               
                xvals = np.linspace(0, 1, 10)
                yvals = np.linspace(0, 1, 10)
                    
            surf_empty = np.zeros((len(xvals), len(yvals)))
            self.latent.add_heatmap(x=xvals, y=yvals, z=surf_empty, opacity=0.0, showscale=False, name="latent_space")
            # plot1 = go.Heatmap(x=xvals, y=yvals, z=surf_empty, opacity=0.0, showscale=False, name="latent_space")   
                    
        # datasets: one trace each, so that they can be told apart and toggled independently
        if len(sc)>0:
            colors = ["white", "magenta", "cyan", "orange", "pink", "lightgreen"]
        else:
            colors = ["black", "magenta", "darkcyan", "orange", "grey", "green"]

        self.dataset_traces = {}      # dataset name -> index of its trace in the figure
        self.datasets_projected = []  # datasets which coordinates are already in their trace
        for i, name in enumerate(options2):
            self.latent.add_scatter(x=[], y=[],
                                     showlegend=True, opacity=0.9, mode="markers",
                                     marker=dict(color=colors[i % len(colors)], size=5), name=name, visible=False)
            self.dataset_traces[name] = len(self.latent.data) - 1

        # path (must remain the last trace, to be drawn on top of the datasets)
        self.latent.add_scatter(x=np.array([]), y=np.array([]),
                showlegend=False, opacity=0.9, mode='lines+markers',
                marker=dict(color='red', size=4))
        # plot3 = go.Scatter(x=np.array([]), y=np.array([]),
        #         showlegend=False, opacity=0.9, mode='lines+markers',
        #         marker=dict(color='red', size=4))

        # self.latent = go.FigureWidget([plot1, plot2, plot3])
        self.latent.update_layout(xaxis_title="latent vector 1", yaxis_title="latent vector 2",
                        autosize=True, width=400, height=350, margin=dict(l=75, r=0, t=40, b=0),
                        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0))
        self.latent.update_xaxes(showspikes=False)
        self.latent.update_yaxes(showspikes=False)

        if len(sc)>0:

            scmin = np.min(sc)
            scmax = np.max(sc)

            # step below to avoid situations whereby temporarily min>max
            try:
                self.range_slider.min = scmin
                self.range_slider.max = scmax
            except Exception:
                self.range_slider.max = scmax
                self.range_slider.min = scmin

            # the value is set after the boundaries, which it would otherwise be clipped to
            self.range_slider.value = (scmin, scmax)
            self.range_slider.step = (scmax-scmin)/100.0
            self.range_slider.disabled = False

        # 3D protein representation (triggered by update of textbox, sampling box, or pathfinding method)
        self.protein = widgets.interactive_output(self.interact_3D, {'mybox': self.mybox, 'samplebox': self.samplebox, 'path': self.drop_path,
                                                                     'steepness': self.slider_steepness, 'prefer': self.drop_prefer,
                                                                     'length': self.drop_length})
     
        ### WIDGETS ARRANGEMENT ###
        
        self.block0 = widgets.VBox([self.fold_datasets, self.range_slider,
                                    self.drop_background, self.drop_path, self.samplebox,
                                    self.slider_steepness, self.drop_prefer, self.drop_length, self.mybox,
                                    self.button_pdb, self.button_save_state, self.button_load_state],
                              layout=Layout(flex='1 1 2', width='auto', border="solid"))

        self.block1 = widgets.VBox([self.latent], layout=Layout(flex='1 1 auto', width='auto'))
        
        # make all items displayed clickable
        with self.output:
            for item in self.latent.data:
                item.on_click(self.on_click)
        
        self.block2 = widgets.VBox([self.protein], layout=Layout(flex='1 5 auto', width='auto'))

        self.scene = widgets.HBox([self.block0, self.block1, self.block2])
        self.scene.layout.align_items = 'center'

        with self.output:
            self.show_datasets(self.selected_datasets())

        if len(self.waypoints) > 0:
            self.mybox.value = " ".join(np.array(self.waypoints).flatten().astype(str))

        # the top-level container is displayed once, and refilled whenever the interface is rebuilt
        if self.container is None:
            self.container = widgets.VBox([self.scene, self.progress, self.output])
            display.clear_output(wait=True)
            display.display(self.container)
        else:
            self.container.children = [self.scene, self.progress, self.output]


